# Copyright 2026 Anthropic, PBC.
# SPDX-License-Identifier: Apache-2.0
"""Fused 3-layer AtomAttentionEncoder / AtomAttentionDecoder + gather kernels (Triton).

Adapted from Anthropic's public Boltz-2 optimization kit
(``boltz2/opt/forward/atom/src/boltz_atom_kernels.py`` and ``boltz_atom.py``).
See ``NOTICE.md`` and ``LICENSE.anthropic`` for provenance and licensing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch

from boltzgen.model.kernels import (
    detect_gpu_profile,
    supports_triton_cuda,
    triton_available,
)

D = 128
HEADS = 4
HD = 32
WQ = 32
WK = 128
HID = 256
DTOK = 768
INV_SQRT_HD = 1.0 / math.sqrt(HD)

_CFG_HIGH_SMEM = {
    "BM_A": 64,
    "WARPS_A": 4,
    "BM_C": 64,
    "BC": 64,
    "WARPS_C": 4,
    "WARPS_B": 2,
    "BD_SEG": 256,
    "STAGES": None,
}
# Tuned for 99 KiB opt-in SMEM GPUs (sm_86/sm_89/sm_120).
# Measured on L4 (sm_89) and RTX PRO 4500 Blackwell (sm_120):
# - BF16: BM=64, BC=32, STAGES=1 fits in 99 KiB and is 42-49% faster than BM=64/BC=64.
# - TF32/IEEE: BM=32, BC=32, STAGES=2 avoids the 131 KiB SMEM overflow of BM=64/BC=64.
_CFG_LOW_SMEM_BF16 = {
    "BM_A": 64,
    "WARPS_A": 4,
    "BM_C": 64,
    "BC": 32,
    "WARPS_C": 4,
    "WARPS_B": 2,
    "BD_SEG": 256,
    "STAGES": 1,
}
_CFG_LOW_SMEM_FP32 = {
    "BM_A": 32,
    "WARPS_A": 4,
    "BM_C": 32,
    "BC": 32,
    "WARPS_C": 4,
    "WARPS_B": 2,
    "BD_SEG": 256,
    "STAGES": 2,
}
_CFG_LOW_SMEM = _CFG_LOW_SMEM_FP32
_CFG = _CFG_HIGH_SMEM


def _atom_cfg(device: torch.device, prec: str = "bf16") -> dict:
    if not detect_gpu_profile(device).low_smem:
        return _CFG_HIGH_SMEM
    return _CFG_LOW_SMEM_BF16 if prec == "bf16" else _CFG_LOW_SMEM_FP32

if triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _mm(a, b, PREC: tl.constexpr, LOWP: tl.constexpr):
        if LOWP:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision=PREC)

    @triton.jit
    def _ln_rows(x, eps):
        mean = tl.sum(x, 1) / 128.0
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, 1) / 128.0
        return xc * (1.0 / tl.sqrt(var + eps))[:, None]

    @triton.jit
    def _adaln_qkvg_rows(
        x,
        crow,
        rows,
        rmask,
        S1,
        B1,
        W1T,
        BQ,
        QKV,
        G,
        eps,
        PREC: tl.constexpr,
        LOWP: tl.constexpr,
        OBF: tl.constexpr,
        BM: tl.constexpr,
    ):
        d = tl.arange(0, 128)
        xn = _ln_rows(x, eps)
        s1 = tl.load(S1 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0)
        b1 = tl.load(B1 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0)
        bmod = s1 * xn + b1
        for n0 in tl.static_range(0, 512, 128):
            w = tl.load(W1T + d[:, None] * 512 + (n0 + d)[None, :])
            acc = _mm(bmod, w, PREC, LOWP)
            if n0 == 0:
                acc = acc + tl.load(BQ + d)[None, :]
            if n0 == 384:
                acc = 1.0 / (1.0 + tl.exp(-acc))
                if OBF:
                    tl.store(
                        G + rows[:, None] * 128 + d[None, :],
                        acc.to(tl.bfloat16),
                        mask=rmask[:, None],
                    )
                else:
                    tl.store(
                        G + rows[:, None] * 128 + d[None, :], acc, mask=rmask[:, None]
                    )
            else:
                if OBF:
                    tl.store(
                        QKV + rows[:, None] * 384 + (n0 + d)[None, :],
                        acc.to(tl.bfloat16),
                        mask=rmask[:, None],
                    )
                else:
                    tl.store(
                        QKV + rows[:, None] * 384 + (n0 + d)[None, :],
                        acc,
                        mask=rmask[:, None],
                    )

    @triton.jit(do_not_specialize=["R", "M", "CMULT", "NTOK"])
    def _k_adaln_qkvg(
        X,
        Q0,
        POS,
        WR,
        QSKIP,
        A2Q,
        TOK,
        S1,
        B1,
        W1T,
        BQ,
        QKV,
        G,
        R,
        M,
        CMULT,
        NTOK,
        eps,
        PRO: tl.constexpr,
        PREC: tl.constexpr,
        LOWP: tl.constexpr,
        OBF: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < R
        rows64 = rows.to(tl.int64)
        bm = rows // M
        atom = rows % M
        crow = ((bm // CMULT) * M + atom).to(tl.int64)
        d = tl.arange(0, 128)
        if PRO == 0:
            x = tl.load(
                X + rows64[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
            ).to(tl.float32)
        elif PRO == 1:
            x = tl.load(
                Q0 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
            ).to(tl.float32)
            for k in tl.static_range(0, 3):
                pk = tl.load(POS + rows64 * 3 + k, mask=rmask, other=0.0).to(tl.float32)
                wk = tl.load(WR + d * 3 + k)
                x = x + pk[:, None] * wk[None, :]
            tl.store(X + rows64[:, None] * 128 + d[None, :], x, mask=rmask[:, None])
        else:
            x = tl.load(
                QSKIP + rows64[:, None] * 128 + d[None, :],
                mask=rmask[:, None],
                other=0.0,
            ).to(tl.float32)
            t = tl.load(TOK + crow, mask=rmask, other=-1)
            has = (t >= 0) & rmask
            tsafe = tl.where(has, t, 0).to(tl.int64)
            add = tl.load(
                A2Q + (bm.to(tl.int64) * NTOK + tsafe)[:, None] * 128 + d[None, :],
                mask=has[:, None],
                other=0.0,
            ).to(tl.float32)
            x = x + add
            tl.store(X + rows64[:, None] * 128 + d[None, :], x, mask=rmask[:, None])
        _adaln_qkvg_rows(
            x, crow, rows64, rmask, S1, B1, W1T, BQ, QKV, G, eps, PREC, LOWP, OBF, BM
        )

    @triton.jit(do_not_specialize=["M", "K", "CMULT", "BMULT", "LD", "LOFF"])
    def _k_win_attn(
        QKV,
        G,
        BIAS,
        PAD,
        OB,
        M,
        K,
        CMULT,
        BMULT,
        LD,
        LOFF,
        inv_sqrt_hd,
        inf,
        PREC: tl.constexpr,
        LOWP: tl.constexpr,
        OBF: tl.constexpr,
    ):
        wi = tl.program_id(0)
        h = tl.program_id(1)
        row0 = wi * 32
        bm = row0 // M
        w = (row0 % M) // 32
        bc = bm // CMULT
        bb = bm // BMULT
        i = tl.arange(0, 32)
        j = tl.arange(0, 128)
        dd = tl.arange(0, 32)
        rows = (row0 + i).to(tl.int64)
        katom = w * 32 - 48 + j
        kin = (katom >= 0) & (katom < M)
        ksafe = tl.where(kin, katom, 0)
        krows = (bm * M + ksafe).to(tl.int64)
        q = tl.load(QKV + rows[:, None] * 384 + (h * 32 + dd)[None, :])
        k = tl.load(
            QKV + krows[:, None] * 384 + (128 + h * 32 + dd)[None, :],
            mask=kin[:, None],
            other=0.0,
        )
        v = tl.load(
            QKV + krows[:, None] * 384 + (256 + h * 32 + dd)[None, :],
            mask=kin[:, None],
            other=0.0,
        )
        mval = tl.load(
            PAD + (bc * M + ksafe).to(tl.int64), mask=kin, other=0.0
        ).to(tl.float32)
        boff = (
            ((bb * K + w).to(tl.int64) * 32 + i.to(tl.int64))[:, None] * 128
            + j.to(tl.int64)[None, :]
        )
        bias = tl.load(BIAS + boff * LD + LOFF + h).to(tl.float32)
        s = _mm(q, tl.trans(k), PREC, LOWP)
        s = s * inv_sqrt_hd + bias
        s = s + (1.0 - mval)[None, :] * (-inf)
        mx = tl.max(s, 1)
        p = tl.exp(s - mx[:, None])
        l = tl.sum(p, 1)
        o = _mm(p, v, PREC, LOWP) / l[:, None]
        g = tl.load(G + rows[:, None] * 128 + (h * 32 + dd)[None, :]).to(tl.float32)
        o = o * g
        if OBF:
            tl.store(
                OB + rows[:, None] * 128 + (h * 32 + dd)[None, :], o.to(tl.bfloat16)
            )
        else:
            tl.store(OB + rows[:, None] * 128 + (h * 32 + dd)[None, :], o)

    @triton.jit(do_not_specialize=["R", "M", "CMULT"])
    def _k_out_transition(
        OB,
        X,
        G1,
        S2,
        B2,
        G2,
        WOT,
        WSGT,
        WABT,
        WBAT,
        NS1,
        NB1,
        NW1T,
        NBQ,
        QKV,
        G,
        WATT,
        QA,
        LNW,
        LNB,
        WPOS,
        RUP,
        R,
        M,
        CMULT,
        eps,
        eps_out,
        EPI: tl.constexpr,
        PREC: tl.constexpr,
        LOWP: tl.constexpr,
        OBF: tl.constexpr,
        BM: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < R
        rows64 = rows.to(tl.int64)
        bm = rows // M
        atom = rows % M
        crow = ((bm // CMULT) * M + atom).to(tl.int64)
        d = tl.arange(0, 128)
        c = tl.arange(0, BC)
        o = tl.load(
            OB + rows64[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        )
        wo = tl.load(WOT + d[:, None] * 128 + d[None, :])
        y = _mm(o, wo, PREC, LOWP)
        x = tl.load(
            X + rows64[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        ).to(tl.float32)
        g1 = tl.load(
            G1 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        )
        a1 = x + g1 * y
        tl.store(X + rows64[:, None] * 128 + d[None, :], a1, mask=rmask[:, None])
        xn = _ln_rows(a1, eps)
        s2 = tl.load(
            S2 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        )
        b2v = tl.load(
            B2 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        )
        b2 = s2 * xn + b2v
        z = tl.zeros((BM, 128), dtype=tl.float32)
        for c0 in tl.static_range(0, 256, BC):
            wx = tl.load(WSGT + d[:, None] * 512 + (c0 + c)[None, :])
            wg = tl.load(WSGT + d[:, None] * 512 + (256 + c0 + c)[None, :])
            wab = tl.load(WABT + d[:, None] * 256 + (c0 + c)[None, :])
            xp = _mm(b2, wx, PREC, LOWP)
            gp = _mm(b2, wg, PREC, LOWP)
            ab = _mm(b2, wab, PREC, LOWP)
            t = (gp * (1.0 / (1.0 + tl.exp(-gp)))) * xp * ab
            wba = tl.load(WBAT + (c0 + c)[:, None] * 128 + d[None, :])
            z += _mm(t, wba, PREC, LOWP)
        a1 = tl.load(
            X + rows64[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        )
        g2 = tl.load(
            G2 + crow[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0
        )
        a2 = a1 + g2 * z
        tl.store(X + rows64[:, None] * 128 + d[None, :], a2, mask=rmask[:, None])
        if EPI == 1:
            _adaln_qkvg_rows(
                a2, crow, rows64, rmask, NS1, NB1, NW1T, NBQ, QKV, G, eps, PREC, LOWP, OBF, BM
            )
        elif EPI == 2:
            for n0 in tl.static_range(0, 768, 128):
                w = tl.load(WATT + d[:, None] * 768 + (n0 + d)[None, :])
                qa = _mm(a2, w, PREC, LOWP)
                qa = tl.maximum(qa, 0.0)
                tl.store(
                    QA + rows64[:, None] * 768 + (n0 + d)[None, :],
                    qa,
                    mask=rmask[:, None],
                )
        elif EPI == 3:
            xn3 = _ln_rows(a2, eps_out)
            xn3 = xn3 * tl.load(LNW + d)[None, :] + tl.load(LNB + d)[None, :]
            for cc in tl.static_range(0, 3):
                wr = tl.load(WPOS + cc * 128 + d)
                val = tl.sum(xn3 * wr[None, :], 1)
                tl.store(RUP + rows64 * 3 + cc, val, mask=rmask)

    @triton.jit(do_not_specialize=["M", "NTOK", "MULT"])
    def _k_segmean(QA, ORDER, OFF, WTOK, A, M, NTOK, MULT, BD: tl.constexpr):
        p = tl.program_id(0)
        cb = tl.program_id(1)
        bm = p // NTOK
        t = p % NTOK
        b = bm // MULT
        cols = cb * BD + tl.arange(0, BD)
        start = tl.load(OFF + b * (NTOK + 1) + t)
        end = tl.load(OFF + b * (NTOK + 1) + t + 1)
        acc = tl.zeros((BD,), dtype=tl.float32)
        for q in range(start, end):
            atom = tl.load(ORDER + b * M + q).to(tl.int64)
            acc += tl.load(QA + (bm.to(tl.int64) * M + atom) * 768 + cols)
        wt = tl.load(WTOK + b * NTOK + t)
        tl.store(A + (bm.to(tl.int64) * NTOK + t) * 768 + cols, acc * wt)

    @triton.jit(do_not_specialize=["M", "K", "DW", "TOTAL"])
    def _k_gather_keys(X, OUT, M, K, DW, TOTAL, BR: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        pc = tl.program_id(1)
        r = pid.to(tl.int64) * BR + tl.arange(0, BR).to(tl.int64)
        rm = r < TOTAL
        b = r // (K * 128)
        rem = r % (K * 128)
        k = rem // 128
        s = rem % 128
        src = k * 32 - 48 + s
        ok = (src >= 0) & (src < M) & rm
        cols = pc * BD + tl.arange(0, BD)
        cm = cols < DW
        v = tl.load(
            X + (b * M + tl.where(ok, src, 0))[:, None] * DW + cols[None, :],
            mask=ok[:, None] & cm[None, :],
            other=0.0,
        )
        v = tl.where(v == 0.0, tl.zeros_like(v), v)
        tl.store(OUT + r[:, None] * DW + cols[None, :], v, mask=rm[:, None] & cm[None, :])


def key_index(K: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Return ``[K * 128]`` source atom index of each window key slot (``-1`` outside)."""
    k = torch.arange(K, device=device).view(K, 1)
    s = torch.arange(128, device=device).view(1, 128)
    src = k * 32 - 48 + s
    src = torch.where((src >= 0) & (src < K * 32), src, torch.full_like(src, -1))
    return src.view(-1)


def gather_keys_torch(x: torch.Tensor, K: int) -> torch.Tensor:
    """Exact PyTorch gather equivalent of ``single_to_keys(x, W=32, H=128)``."""
    B, N, Dw = x.shape
    assert N == K * 32
    idx = key_index(K, x.device)
    ok = idx >= 0
    out = x[:, idx.clamp(min=0), :]
    out = torch.where(ok.view(1, -1, 1), out, torch.zeros((), dtype=x.dtype, device=x.device))
    return out.view(B, K, 128, Dw).contiguous()


_GATHER_KEYS_TRITON_DISABLED = False


def _gather_keys_triton(x: torch.Tensor, K: int) -> torch.Tensor:
    B, M, Dw = x.shape
    with torch.cuda.device(x.device):
        out = torch.empty((B, K, 128, Dw), dtype=x.dtype, device=x.device)
        total = B * K * 128
        BD = 128 if Dw >= 128 else max(16, triton.next_power_of_2(Dw))
        BR = 32 if Dw >= 64 else 128
        grid = (triton.cdiv(total, BR), triton.cdiv(Dw, BD))
        _k_gather_keys[grid](x, out, M, K, Dw, total, BR=BR, BD=BD, num_warps=4)
        return out


def gather_keys(
    x: torch.Tensor, K: int, *, use_kernels: bool = True
) -> torch.Tensor:
    """Gather window keys ``[B, K*32, Dw] -> [B, K, 128, Dw]`` (W=32, H=128)."""
    global _GATHER_KEYS_TRITON_DISABLED
    B, N, Dw = x.shape
    M = K * 32
    assert N == M, (N, K)
    x = x.contiguous()
    if (
        use_kernels
        and not _GATHER_KEYS_TRITON_DISABLED
        and not torch.is_grad_enabled()
        and not x.requires_grad
        and supports_triton_cuda(x.device, min_cc=8)
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        try:
            return _gather_keys_triton(x, K)
        except Exception as exc:  # noqa: BLE001
            if (
                isinstance(exc, (ValueError, TypeError, torch.cuda.OutOfMemoryError))
                or "out of memory" in str(exc).lower()
            ):
                raise
            _GATHER_KEYS_TRITON_DISABLED = True
    return gather_keys_torch(x, K)


def _prec_args(prec: str) -> tuple[str, bool]:
    lowp = prec == "bf16"
    return ("ieee" if lowp else prec), lowp


def _pack_atom_layer(layer: torch.nn.Module, device: torch.device) -> dict:
    apb = layer.pair_bias_attn
    f = lambda t: t.detach().to(device=device, dtype=torch.float32).contiguous()  # noqa: E731
    W1 = torch.cat(
        [apb.proj_q.weight, apb.proj_k.weight, apb.proj_v.weight, apb.proj_g.weight],
        dim=0,
    )
    lw = {
        "W1T": f(W1.t()),
        "BQ": f(apb.proj_q.bias),
        "WOT": f(apb.proj_o.weight.t()),
        "WSGT": f(layer.transition.swish_gate[0].weight.t()),
        "WABT": f(layer.transition.a_to_b.weight.t()),
        "WBAT": f(layer.transition.b_to_a.weight.t()),
        "eps": float(layer.adaln.a_norm.eps),
        "eps2": float(layer.transition.adaln.a_norm.eps),
        "inf": float(apb.inf),
    }
    lw["bf16"] = {
        k: v.to(torch.bfloat16)
        for k, v in lw.items()
        if torch.is_tensor(v) and k != "BQ"
    }
    return lw


def _lw_for(lw: dict, hoist: dict, prec: str) -> dict:
    d = (
        dict(lw["bf16"])
        if prec == "bf16"
        else {k: v for k, v in lw.items() if torch.is_tensor(v)}
    )
    d["BQ"] = lw["BQ"]
    d.update(hoist)
    return d


def _layer_hoists(layer: torch.nn.Module, c: torch.Tensor) -> dict[str, torch.Tensor]:
    w_dtype = layer.adaln.s_norm.weight.dtype
    c_in = c if c.dtype == w_dtype else c.to(w_dtype)
    sn = layer.adaln.s_norm(c_in)
    S1 = torch.sigmoid(layer.adaln.s_scale(sn))
    B1 = layer.adaln.s_bias(sn)
    G1 = layer.output_projection(c_in)
    sn2 = layer.transition.adaln.s_norm(c_in)
    S2 = torch.sigmoid(layer.transition.adaln.s_scale(sn2))
    B2 = layer.transition.adaln.s_bias(sn2)
    G2 = layer.transition.output_projection(c_in)
    return {
        "S1": S1.float().contiguous(),
        "B1": B1.float().contiguous(),
        "G1": G1.float().contiguous(),
        "S2": S2.float().contiguous(),
        "B2": B2.float().contiguous(),
        "G2": G2.float().contiguous(),
    }


def atom_fused_supported(score_model: torch.nn.Module, device: torch.device) -> bool:
    """Return True if ``score_model``'s atom encoder/decoder match the fused Triton layout."""
    if score_model.training or not supports_triton_cuda(device, min_cc=8):
        return False
    enc = getattr(score_model, "atom_attention_encoder", None)
    dec = getattr(score_model, "atom_attention_decoder", None)
    if enc is None or dec is None:
        return False
    if not getattr(enc, "structure_prediction", False):
        return False
    if getattr(enc, "gaussian_random_3d_encoding_dim", 0) != 0:
        return False
    if getattr(dec, "predict_res_type", False):
        return False
    if (
        int(enc.atoms_per_window_queries) != WQ
        or int(enc.atoms_per_window_keys) != WK
        or int(dec.atom_decoder.attn_window_queries) != WQ
        or int(dec.atom_decoder.attn_window_keys) != WK
    ):
        return False
    enc_layers = enc.atom_encoder.diffusion_transformer.layers
    dec_layers = dec.atom_decoder.diffusion_transformer.layers
    if len(enc_layers) != 3 or len(dec_layers) != 3:
        return False
    if int(enc.r_to_q_trans.out_features) != D or int(enc.r_to_q_trans.in_features) != 3:
        return False
    if int(enc.atom_to_token_trans[0].out_features) != DTOK:
        return False
    if int(dec.a_to_q_trans.in_features) != DTOK or int(dec.a_to_q_trans.out_features) != D:
        return False
    for ly in list(enc_layers) + list(dec_layers):
        apb = ly.pair_bias_attn
        if (
            int(apb.c_s) != D
            or int(apb.num_heads) != HEADS
            or int(apb.head_dim) != HD
            or getattr(apb, "use_qk_norm", False)
            or getattr(apb, "compute_pair_bias", True)
            or not isinstance(ly.post_lnorm, torch.nn.Identity)
            or int(ly.transition.b_to_a.in_features) != HID
        ):
            return False
    return True


def _atom_weight_version(score_model: torch.nn.Module) -> Optional[tuple]:
    enc = score_model.atom_attention_encoder
    dec = score_model.atom_attention_decoder
    entries = []
    for mod in (enc, dec):
        for p in mod.parameters():
            if p.is_inference():
                return None
            entries.append((p.data_ptr(), p._version, p.dtype, p.device))
    return tuple(entries)


def get_packed_atom_weights(score_model: torch.nn.Module, device: torch.device) -> dict:
    """Return cached packed weights on ``score_model`` for fused atom encoder/decoder."""
    ver = _atom_weight_version(score_model)
    cached = getattr(score_model, "_fast_atom_weights", None)
    if (
        ver is not None
        and cached is not None
        and cached["device"] == device
        and cached.get("ver") == ver
    ):
        return cached
    enc = score_model.atom_attention_encoder
    dec = score_model.atom_attention_decoder
    f = lambda t: t.detach().to(device=device, dtype=torch.float32).contiguous()  # noqa: E731
    with torch.no_grad():
        w = {
            "device": device,
            "ver": ver,
            "enc": [
                _pack_atom_layer(ly, device)
                for ly in enc.atom_encoder.diffusion_transformer.layers
            ],
            "dec": [
                _pack_atom_layer(ly, device)
                for ly in dec.atom_decoder.diffusion_transformer.layers
            ],
            "WR": f(enc.r_to_q_trans.weight),
            "WATT": f(enc.atom_to_token_trans[0].weight.t()),
            "LNW": f(dec.atom_feat_to_atom_pos_update[0].weight),
            "LNB": f(dec.atom_feat_to_atom_pos_update[0].bias),
            "eps_out": float(dec.atom_feat_to_atom_pos_update[0].eps),
            "WPOS": f(dec.atom_feat_to_atom_pos_update[1].weight),
        }
        w["WATT_bf16"] = w["WATT"].to(torch.bfloat16)
    if ver is not None:
        score_model._fast_atom_weights = w
    return w


def invalidate_atom_cache(score_model: torch.nn.Module) -> None:
    """Clear packed atom weights on ``score_model`` (must be called after weight swaps)."""
    if hasattr(score_model, "_fast_atom_weights"):
        score_model._fast_atom_weights = None


@dataclass
class AtomSamplePack:
    """Step-invariant per-sample() atom conditioning and CSR tables."""

    B: int
    M: int
    NT: int
    prec: str
    pad: torch.Tensor
    tok: torch.Tensor
    wtok: torch.Tensor
    order: torch.Tensor
    off: torch.Tensor
    q0: torch.Tensor
    enc_bias: torch.Tensor
    dec_bias: torch.Tensor
    enc_hoists: list[Dict[str, torch.Tensor]]
    dec_hoists: list[Dict[str, torch.Tensor]]


def prepare_atom_sample_pack(
    score_model: torch.nn.Module,
    feats: dict,
    diffusion_conditioning: dict,
    *,
    prec: str = "bf16",
) -> Optional[AtomSamplePack]:
    """Precompute step-invariant atom CSR indices and 6-layer AdaLN/gate tensors once per sample()."""
    a2t = feats["atom_to_token"]
    pad = feats["atom_pad_mask"]
    B, M = int(pad.shape[0]), int(pad.shape[1])
    NT = int(a2t.shape[-1])
    if M == 0 or (M % WQ) != 0:
        return None
    enc_bias = diffusion_conditioning["atom_enc_bias"]
    dec_bias = diffusion_conditioning["atom_dec_bias"]
    Kw = M // WQ
    if (
        enc_bias.dim() != 5
        or dec_bias.dim() != 5
        or enc_bias.shape[:4] != (B, Kw, WQ, WK)
        or dec_bias.shape[:4] != (B, Kw, WQ, WK)
        or enc_bias.shape[4] != 12
        or dec_bias.shape[4] != 12
    ):
        return None
    dev = pad.device
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        a2tf = a2t.float()
        rs = a2tf.sum(-1)
        is_onehot = bool(((a2t == 0) | (a2t == 1)).all().item()) and bool(
            ((rs == 0) | (rs == 1)).all().item()
        )
        if not is_onehot:
            return None
        tok = torch.where(
            rs > 0.5, a2tf.argmax(-1), torch.full_like(rs, -1, dtype=torch.long)
        ).to(torch.int32)
        cnt = a2tf.sum(1)
        wtok = (1.0 / (cnt + 1e-6)).contiguous()
        order = torch.argsort(
            torch.where(tok >= 0, tok, torch.full_like(tok, NT)).long(),
            dim=1,
            stable=True,
        ).to(torch.int32)
        off = torch.zeros((B, NT + 1), dtype=torch.int32, device=dev)
        off[:, 1:] = torch.cumsum(cnt.round().to(torch.int32), dim=1).to(torch.int32)

        cu = diffusion_conditioning["c"].float().contiguous()
        q0 = diffusion_conditioning["q"].float().contiguous()
        enc_hoists = [
            _layer_hoists(ly, cu)
            for ly in score_model.atom_attention_encoder.atom_encoder.diffusion_transformer.layers
        ]
        dec_hoists = [
            _layer_hoists(ly, cu)
            for ly in score_model.atom_attention_decoder.atom_decoder.diffusion_transformer.layers
        ]
    return AtomSamplePack(
        B=B,
        M=M,
        NT=NT,
        prec=prec,
        pad=pad.float().contiguous(),
        tok=tok.contiguous(),
        wtok=wtok,
        order=order.contiguous(),
        off=off.contiguous(),
        q0=q0,
        enc_bias=enc_bias.contiguous(),
        dec_bias=dec_bias.contiguous(),
        enc_hoists=enc_hoists,
        dec_hoists=dec_hoists,
    )


def _run_fused_atom_layers(
    part_weights: list[dict],
    part_hoists: list[dict[str, torch.Tensor]],
    x: torch.Tensor,
    qkv: torch.Tensor,
    g: torch.Tensor,
    ob: torch.Tensor,
    bias: torch.Tensor,
    pad: torch.Tensor,
    m: int,
    R: int,
    M: int,
    Kw: int,
    prec: str,
    tail_fn,
    cfg: dict,
) -> None:
    PREC, LOWP = _prec_args(prec)
    LD = int(bias.shape[-1])
    BM_C, BC = cfg["BM_C"], cfg["BC"]
    stage_kw = {"num_stages": cfg["STAGES"]} if cfg["STAGES"] is not None else {}
    grid_attn = (R // WQ, HEADS)
    grid_c = (triton.cdiv(R, BM_C),)
    obf_qkv = qkv.dtype == torch.bfloat16
    obf_ob = ob.dtype == torch.bfloat16
    dm = x
    for i in range(3):
        lw = _lw_for(part_weights[i], part_hoists[i], prec)
        _k_win_attn[grid_attn](
            qkv,
            g,
            bias,
            pad,
            ob,
            M,
            Kw,
            m,
            m,
            LD,
            HEADS * i,
            INV_SQRT_HD,
            part_weights[i]["inf"],
            PREC=PREC,
            LOWP=LOWP,
            OBF=obf_ob,
            num_warps=cfg["WARPS_B"],
            **stage_kw,
        )
        if i < 2:
            nlw = _lw_for(part_weights[i + 1], part_hoists[i + 1], prec)
            _k_out_transition[grid_c](
                ob,
                x,
                lw["G1"],
                lw["S2"],
                lw["B2"],
                lw["G2"],
                lw["WOT"],
                lw["WSGT"],
                lw["WABT"],
                lw["WBAT"],
                nlw["S1"],
                nlw["B1"],
                nlw["W1T"],
                nlw["BQ"],
                qkv,
                g,
                dm,
                dm,
                dm,
                dm,
                dm,
                dm,
                R,
                M,
                m,
                part_weights[i]["eps2"],
                part_weights[i]["eps2"],
                EPI=1,
                PREC=PREC,
                LOWP=LOWP,
                OBF=obf_qkv,
                BM=BM_C,
                BC=BC,
                num_warps=cfg["WARPS_C"],
                **stage_kw,
            )
        else:
            tail_fn(lw)


def fused_atom_encoder(
    weights: dict,
    pack: AtomSamplePack,
    r_noisy: torch.Tensor,
    multiplicity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused 3-layer AtomAttentionEncoder + CSR token mean aggregation.

    Returns ``(a [B*m, NT, 768], q_skip [B*m, M, 128])``.
    """
    with torch.cuda.device(r_noisy.device):
        return _fused_atom_encoder_impl(weights, pack, r_noisy, multiplicity)


def _fused_atom_encoder_impl(
    weights: dict,
    pack: AtomSamplePack,
    r_noisy: torch.Tensor,
    multiplicity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, M, NT = pack.B, pack.M, pack.NT
    m = int(multiplicity)
    R = B * m * M
    Kw = M // WQ
    prec = pack.prec
    PREC, LOWP = _prec_args(prec)
    dev = r_noisy.device
    cfg = _atom_cfg(dev, prec)
    stage_kw = {"num_stages": cfg["STAGES"]} if cfg["STAGES"] is not None else {}
    act = torch.bfloat16 if prec == "bf16" else torch.float32

    x = torch.empty((R, D), dtype=torch.float32, device=dev)
    qkv = torch.empty((R, 3 * D), dtype=act, device=dev)
    g = torch.empty((R, D), dtype=act, device=dev)
    ob = torch.empty((R, D), dtype=act, device=dev)
    qa = torch.empty((R, DTOK), dtype=torch.float32, device=dev)
    a = torch.empty((B * m, NT, DTOK), dtype=torch.float32, device=dev)

    pos = r_noisy.reshape(R, 3).contiguous().float()
    lw0 = _lw_for(weights["enc"][0], pack.enc_hoists[0], prec)
    BM_A = cfg["BM_A"]
    _k_adaln_qkvg[(triton.cdiv(R, BM_A),)](
        x,
        pack.q0,
        pos,
        weights["WR"],
        x,
        x,
        pack.tok,
        lw0["S1"],
        lw0["B1"],
        lw0["W1T"],
        lw0["BQ"],
        qkv,
        g,
        R,
        M,
        m,
        NT,
        weights["enc"][0]["eps"],
        PRO=1,
        PREC=PREC,
        LOWP=LOWP,
        OBF=(act == torch.bfloat16),
        BM=BM_A,
        num_warps=cfg["WARPS_A"],
        **stage_kw,
    )

    watt = weights["WATT_bf16"] if prec == "bf16" else weights["WATT"]
    BM_C, BC = cfg["BM_C"], cfg["BC"]
    grid_c = (triton.cdiv(R, BM_C),)

    def _tail(lw: dict) -> None:
        _k_out_transition[grid_c](
            ob,
            x,
            lw["G1"],
            lw["S2"],
            lw["B2"],
            lw["G2"],
            lw["WOT"],
            lw["WSGT"],
            lw["WABT"],
            lw["WBAT"],
            x,
            x,
            x,
            x,
            qkv,
            g,
            watt,
            qa,
            x,
            x,
            x,
            x,
            R,
            M,
            m,
            weights["enc"][2]["eps2"],
            weights["enc"][2]["eps2"],
            EPI=2,
            PREC=PREC,
            LOWP=LOWP,
            OBF=(act == torch.bfloat16),
            BM=BM_C,
            BC=BC,
            num_warps=cfg["WARPS_C"],
            **stage_kw,
        )

    _run_fused_atom_layers(
        weights["enc"],
        pack.enc_hoists,
        x,
        qkv,
        g,
        ob,
        pack.enc_bias,
        pack.pad,
        m,
        R,
        M,
        Kw,
        prec,
        _tail,
        cfg,
    )

    BD_SEG = cfg["BD_SEG"]
    _k_segmean[(B * m * NT, DTOK // BD_SEG)](
        qa,
        pack.order,
        pack.off,
        pack.wtok,
        a,
        M,
        NT,
        m,
        BD=BD_SEG,
        num_warps=4,
    )
    return a, x.view(B * m, M, D)


def fused_atom_decoder(
    decoder_module: torch.nn.Module,
    weights: dict,
    pack: AtomSamplePack,
    a: torch.Tensor,
    q_skip: torch.Tensor,
    multiplicity: int,
) -> torch.Tensor:
    """Run fused 3-layer AtomAttentionDecoder + final coordinate update projection."""
    with torch.cuda.device(a.device):
        return _fused_atom_decoder_impl(
            decoder_module, weights, pack, a, q_skip, multiplicity
        )


def _fused_atom_decoder_impl(
    decoder_module: torch.nn.Module,
    weights: dict,
    pack: AtomSamplePack,
    a: torch.Tensor,
    q_skip: torch.Tensor,
    multiplicity: int,
) -> torch.Tensor:
    B, M, NT = pack.B, pack.M, pack.NT
    m = int(multiplicity)
    R = B * m * M
    Kw = M // WQ
    prec = pack.prec
    PREC, LOWP = _prec_args(prec)
    dev = a.device
    cfg = _atom_cfg(dev, prec)
    stage_kw = {"num_stages": cfg["STAGES"]} if cfg["STAGES"] is not None else {}
    act = torch.bfloat16 if prec == "bf16" else torch.float32

    with torch.autocast("cuda", enabled=False):
        w_dtype = decoder_module.a_to_q_trans.weight.dtype
        a_in = a if a.dtype == w_dtype else a.to(w_dtype)
        a_to_q = decoder_module.a_to_q_trans(a_in).float().contiguous()

    x = torch.empty((R, D), dtype=torch.float32, device=dev)
    qkv = torch.empty((R, 3 * D), dtype=act, device=dev)
    g = torch.empty((R, D), dtype=act, device=dev)
    ob = torch.empty((R, D), dtype=act, device=dev)
    rup = torch.empty((R, 3), dtype=torch.float32, device=dev)

    qskip = q_skip.reshape(R, D).contiguous()
    lw0 = _lw_for(weights["dec"][0], pack.dec_hoists[0], prec)
    BM_A = cfg["BM_A"]
    _k_adaln_qkvg[(triton.cdiv(R, BM_A),)](
        x,
        x,
        x,
        x,
        qskip,
        a_to_q,
        pack.tok,
        lw0["S1"],
        lw0["B1"],
        lw0["W1T"],
        lw0["BQ"],
        qkv,
        g,
        R,
        M,
        m,
        NT,
        weights["dec"][0]["eps"],
        PRO=2,
        PREC=PREC,
        LOWP=LOWP,
        OBF=(act == torch.bfloat16),
        BM=BM_A,
        num_warps=cfg["WARPS_A"],
        **stage_kw,
    )

    BM_C, BC = cfg["BM_C"], cfg["BC"]
    grid_c = (triton.cdiv(R, BM_C),)

    def _tail(lw: dict) -> None:
        _k_out_transition[grid_c](
            ob,
            x,
            lw["G1"],
            lw["S2"],
            lw["B2"],
            lw["G2"],
            lw["WOT"],
            lw["WSGT"],
            lw["WABT"],
            lw["WBAT"],
            x,
            x,
            x,
            x,
            qkv,
            g,
            x,
            x,
            weights["LNW"],
            weights["LNB"],
            weights["WPOS"],
            rup,
            R,
            M,
            m,
            weights["dec"][2]["eps2"],
            weights["eps_out"],
            EPI=3,
            PREC=PREC,
            LOWP=LOWP,
            OBF=(act == torch.bfloat16),
            BM=BM_C,
            BC=BC,
            num_warps=cfg["WARPS_C"],
            **stage_kw,
        )

    _run_fused_atom_layers(
        weights["dec"],
        pack.dec_hoists,
        x,
        qkv,
        g,
        ob,
        pack.dec_bias,
        pack.pad,
        m,
        R,
        M,
        Kw,
        prec,
        _tail,
        cfg,
    )
    return rup.view(B * m, M, 3)
