# Copyright 2026 Anthropic, PBC.
# SPDX-License-Identifier: Apache-2.0
"""Fused 24-layer token DiffusionTransformer kernels (Triton + cuBLAS).

Adapted from Anthropic's public Boltz-2 optimization kit
(``boltz2/opt/forward/sampler/src/bz_sampler_dit.py``) and extended with
multiplicity-deduplicated single conditioning (``cmult``) so BoltzGen's
batched diffusion steps compute the 24-layer conditioning projections once per
unique trunk row instead of repeating them across every design in the batch.

See ``NOTICE.md`` and ``LICENSE.anthropic`` for provenance and licensing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from boltzgen.model.kernels import (
    detect_gpu_profile,
    supports_triton_cuda,
    triton_available,
)

if triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _adaln_kernel(
        X,
        SA,
        CS,
        CH,
        BCS,
        XOUT,
        OUT,
        N,
        CMULT,
        D: tl.constexpr,
        BD: tl.constexpr,
        eps,
        sx,
        ssa,
        scs,
        sch,
        sxo,
        so,
        ADD_SA: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Optional residual add ``x = X + SA[cm]`` followed by AdaLN.

        ``OUT[m, :] = sigmoid(CS[cm, :] + BCS) * LN(x) + CH[cm, :]`` in FP32,
        where ``cm = (m // (CMULT * N)) * N + (m % N)`` maps multiplicity rows
        onto deduplicated single-conditioning rows.
        """
        m = tl.program_id(0).to(tl.int64)
        bm = m // N
        tok = m % N
        cm = (bm // CMULT) * N + tok
        offs = tl.arange(0, BD)
        msk = offs < D
        x = tl.load(X + m * sx + offs, mask=msk, other=0.0).to(tl.float32)
        if ADD_SA:
            sa = tl.load(SA + cm * ssa + offs, mask=msk, other=0.0).to(tl.float32)
            x = x + sa
            tl.store(XOUT + m * sxo + offs, x, mask=msk)
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(msk, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        cs = tl.load(CS + cm * scs + offs, mask=msk, other=0.0).to(
            tl.float32
        ) + tl.load(BCS + offs, mask=msk, other=0.0).to(tl.float32)
        ch = tl.load(CH + cm * sch + offs, mask=msk, other=0.0).to(tl.float32)
        a = tl.sigmoid(cs) * (xc * rstd) + ch
        if OUT_BF16:
            tl.store(OUT + m * so + offs, a.to(tl.bfloat16), mask=msk)
        else:
            tl.store(OUT + m * so + offs, a, mask=msk)

    @triton.jit
    def _gate_res_adaln_kernel(
        X,
        Y,
        OG,
        BOG,
        XOUT,
        CS,
        CH,
        BCS,
        AOUT,
        N,
        CMULT,
        D: tl.constexpr,
        BD: tl.constexpr,
        eps,
        sx,
        sy,
        sog,
        sxo,
        scs,
        sch,
        sao,
        HAS_ADALN: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """FP32 gated residual update fused with the next AdaLN."""
        m = tl.program_id(0).to(tl.int64)
        bm = m // N
        tok = m % N
        cm = (bm // CMULT) * N + tok
        offs = tl.arange(0, BD)
        msk = offs < D
        x = tl.load(X + m * sx + offs, mask=msk, other=0.0).to(tl.float32)
        y = tl.load(Y + m * sy + offs, mask=msk, other=0.0).to(tl.float32)
        og = tl.load(OG + cm * sog + offs, mask=msk, other=0.0).to(
            tl.float32
        ) + tl.load(BOG + offs, mask=msk, other=0.0).to(tl.float32)
        xn = x + tl.sigmoid(og) * y
        tl.store(XOUT + m * sxo + offs, xn, mask=msk)
        if HAS_ADALN:
            mean = tl.sum(tl.where(msk, xn, 0.0), axis=0) / D
            xc = tl.where(msk, xn - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) / D
            rstd = 1.0 / tl.sqrt(var + eps)
            cs = tl.load(CS + cm * scs + offs, mask=msk, other=0.0).to(
                tl.float32
            ) + tl.load(BCS + offs, mask=msk, other=0.0).to(tl.float32)
            ch = tl.load(CH + cm * sch + offs, mask=msk, other=0.0).to(tl.float32)
            a = tl.sigmoid(cs) * (xc * rstd) + ch
            if OUT_BF16:
                tl.store(AOUT + m * sao + offs, a.to(tl.bfloat16), mask=msk)
            else:
                tl.store(AOUT + m * sao + offs, a, mask=msk)

    @triton.jit
    def _ln_kernel(
        X,
        W,
        B,
        OUT,
        D: tl.constexpr,
        BD: tl.constexpr,
        eps,
        sx,
        so,
        HAS_W: tl.constexpr,
        HAS_B: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Row-wise LayerNorm in FP32 with optional affine weight/bias and BF16 cast."""
        m = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        msk = offs < D
        x = tl.load(X + m * sx + offs, mask=msk, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(msk, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        y = xc * (1.0 / tl.sqrt(var + eps))
        if HAS_W:
            y = y * tl.load(W + offs, mask=msk, other=0.0).to(tl.float32)
        if HAS_B:
            y = y + tl.load(B + offs, mask=msk, other=0.0).to(tl.float32)
        if OUT_BF16:
            tl.store(OUT + m * so + offs, y.to(tl.bfloat16), mask=msk)
        else:
            tl.store(OUT + m * so + offs, y, mask=msk)

    @triton.jit
    def _swiglu_ab_kernel(
        T,
        OUT,
        HID: tl.constexpr,
        BH: tl.constexpr,
        st,
        so,
        OUT_BF16: tl.constexpr,
    ):
        """BoltzGen ConditionedTransitionBlock inner activation on packed [swish(2*HID) | a_to_b(HID)].

        Computes ``silu(T[:, HID:2*HID]) * T[:, 0:HID] * T[:, 2*HID:3*HID]`` in FP32.
        """
        m = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BH)
        msk = offs < HID
        x = tl.load(T + m * st + offs, mask=msk, other=0.0).to(tl.float32)
        gt = tl.load(T + m * st + HID + offs, mask=msk, other=0.0).to(tl.float32)
        ab = tl.load(T + m * st + 2 * HID + offs, mask=msk, other=0.0).to(tl.float32)
        h = gt * tl.sigmoid(gt) * x * ab
        if OUT_BF16:
            tl.store(OUT + m * so + offs, h.to(tl.bfloat16), mask=msk)
        else:
            tl.store(OUT + m * so + offs, h, mask=msk)

    @triton.jit
    def _fb_dot(a, b, acc, PREC: tl.constexpr):
        if PREC == 3:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
        elif PREC == 1:
            return tl.dot(
                a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32"
            )
        else:
            return tl.dot(
                a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee"
            )

    @triton.jit
    def _fb_tile(
        QKVG,
        BIAS,
        k0,
        L,
        row0,
        s_row,
        s_bq,
        h,
        offs_q,
        q_mask,
        q0,
        q1,
        m_i,
        l_i,
        acc0,
        acc1,
        offs_d0,
        offs_d1,
        D: tl.constexpr,
        HD: tl.constexpr,
        BQ: tl.constexpr,
        BKV: tl.constexpr,
        PREC: tl.constexpr,
        MASKED: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        offs_k = k0 + tl.arange(0, BKV)
        rows_k = row0 + offs_k
        if MASKED:
            k_valid = offs_k < L
            k0t = tl.load(
                QKVG + rows_k[None, :] * s_row + (D + h * HD + offs_d0)[:, None],
                mask=k_valid[None, :],
                other=0.0,
            )
            k1t = tl.load(
                QKVG + rows_k[None, :] * s_row + (D + h * HD + offs_d1)[:, None],
                mask=k_valid[None, :],
                other=0.0,
            )
            bias = tl.load(
                BIAS + offs_q[:, None] * s_bq + offs_k[None, :],
                mask=q_mask[:, None] & k_valid[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            k0t = tl.load(
                QKVG + rows_k[None, :] * s_row + (D + h * HD + offs_d0)[:, None]
            )
            k1t = tl.load(
                QKVG + rows_k[None, :] * s_row + (D + h * HD + offs_d1)[:, None]
            )
            bias = tl.load(
                BIAS + offs_q[:, None] * s_bq + offs_k[None, :],
                mask=q_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        s = tl.zeros([BQ, BKV], dtype=tl.float32)
        s = _fb_dot(q0, k0t, s, PREC)
        s = _fb_dot(q1, k1t, s, PREC)
        s = s + bias * LOG2E
        if MASKED:
            s = tl.where(k_valid[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        if MASKED:
            p = tl.where(k_valid[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        if MASKED:
            v0 = tl.load(
                QKVG + rows_k[:, None] * s_row + (2 * D + h * HD + offs_d0)[None, :],
                mask=k_valid[:, None],
                other=0.0,
            )
            v1 = tl.load(
                QKVG + rows_k[:, None] * s_row + (2 * D + h * HD + offs_d1)[None, :],
                mask=k_valid[:, None],
                other=0.0,
            )
        else:
            v0 = tl.load(
                QKVG + rows_k[:, None] * s_row + (2 * D + h * HD + offs_d0)[None, :]
            )
            v1 = tl.load(
                QKVG + rows_k[:, None] * s_row + (2 * D + h * HD + offs_d1)[None, :]
            )
        if PREC == 3:
            p = p.to(tl.bfloat16)
        acc0 = _fb_dot(p, v0, acc0, PREC)
        acc1 = _fb_dot(p, v1, acc1, PREC)
        return m_new, l_i, acc0, acc1

    @triton.jit
    def _flash_bias_kernel(
        QKVG,
        QB,
        BIAS,
        OUT,
        L,
        s_row,
        s_bh,
        s_bq,
        s_out,
        scale,
        H: tl.constexpr,
        HD: tl.constexpr,
        D: tl.constexpr,
        PREC: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BQ: tl.constexpr,
        BKV: tl.constexpr,
    ):
        """Flash pair-biased attention for HD=48 (32+16 slabs) with fused sigmoid gate."""
        LOG2E: tl.constexpr = 1.4426950408889634
        if PREC == 3:
            tl.static_assert(
                QKVG.dtype.element_ty == tl.bfloat16,
                "PREC=3 (bf16 products) requires bf16 activations",
            )
        else:
            tl.static_assert(
                QKVG.dtype.element_ty == tl.float32,
                "PREC=1|0 (tf32|ieee products) requires fp32 activations",
            )
        pid_q = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        row0 = b * L
        offs_q = pid_q * BQ + tl.arange(0, BQ)
        offs_d0 = tl.arange(0, 32)
        offs_d1 = 32 + tl.arange(0, 16)
        q_mask = offs_q < L
        rows_q = row0 + offs_q
        q0 = tl.load(
            QKVG + rows_q[:, None] * s_row + (h * HD + offs_d0)[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        q1 = tl.load(
            QKVG + rows_q[:, None] * s_row + (h * HD + offs_d1)[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        q0 = (q0 + tl.load(QB + h * HD + offs_d0).to(tl.float32)[None, :]) * (
            scale * LOG2E
        )
        q1 = (q1 + tl.load(QB + h * HD + offs_d1).to(tl.float32)[None, :]) * (
            scale * LOG2E
        )
        if PREC == 3:
            q0 = q0.to(tl.bfloat16)
            q1 = q1.to(tl.bfloat16)
        m_i = tl.full([BQ], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BQ], dtype=tl.float32)
        acc0 = tl.zeros([BQ, 32], dtype=tl.float32)
        acc1 = tl.zeros([BQ, 16], dtype=tl.float32)
        BIAS_h = BIAS + h * s_bh
        L_full = (L // BKV) * BKV
        for k0 in range(0, L_full, BKV):
            m_i, l_i, acc0, acc1 = _fb_tile(
                QKVG,
                BIAS_h,
                k0,
                L,
                row0,
                s_row,
                s_bq,
                h,
                offs_q,
                q_mask,
                q0,
                q1,
                m_i,
                l_i,
                acc0,
                acc1,
                offs_d0,
                offs_d1,
                D,
                HD,
                BQ,
                BKV,
                PREC,
                False,
            )
        if L_full < L:
            m_i, l_i, acc0, acc1 = _fb_tile(
                QKVG,
                BIAS_h,
                L_full,
                L,
                row0,
                s_row,
                s_bq,
                h,
                offs_q,
                q_mask,
                q0,
                q1,
                m_i,
                l_i,
                acc0,
                acc1,
                offs_d0,
                offs_d1,
                D,
                HD,
                BQ,
                BKV,
                PREC,
                True,
            )
        g0 = tl.load(
            QKVG + rows_q[:, None] * s_row + (3 * D + h * HD + offs_d0)[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        g1 = tl.load(
            QKVG + rows_q[:, None] * s_row + (3 * D + h * HD + offs_d1)[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o0 = acc0 * inv[:, None] * tl.sigmoid(g0)
        o1 = acc1 * inv[:, None] * tl.sigmoid(g1)
        p0 = OUT + rows_q[:, None] * s_out + (h * HD + offs_d0)[None, :]
        p1 = OUT + rows_q[:, None] * s_out + (h * HD + offs_d1)[None, :]
        if OUT_BF16:
            tl.store(p0, o0.to(tl.bfloat16), mask=q_mask[:, None])
            tl.store(p1, o1.to(tl.bfloat16), mask=q_mask[:, None])
        else:
            tl.store(p0, o0, mask=q_mask[:, None])
            tl.store(p1, o1, mask=q_mask[:, None])


def _nw(dim: int) -> int:
    return 4 if dim <= 1024 else 8


def _flash_cfg(
    seq_len: int,
    prec: str,
    *,
    low_smem: bool = False,
    cc: Optional[tuple[int, int]] = None,
) -> tuple[int, int, int, int]:
    if low_smem:
        if prec == "ieee":
            return (64, 32, 4, 1)
        if cc == (8, 6):
            # Measured on NVIDIA A10G (sm_86, 99 KiB SMEM).
            if prec == "tf32":
                return (32, 32, 2, 2) if seq_len <= 256 else (64, 32, 4, 2)
            if seq_len <= 256:
                return (32, 64, 2, 2)
            if seq_len <= 512:
                return (64, 128, 4, 1)
            return (64, 32, 4, 1)
        if cc == (8, 9):
            # Measured on NVIDIA L4 (sm_89, 99 KiB SMEM).
            if prec == "tf32":
                return (64, 32, 4, 2)
            if seq_len <= 256:
                return (64, 128, 4, 1)
            if seq_len <= 512:
                return (64, 64, 4, 1)
            return (64, 64, 4, 2)
        if cc is not None and cc[0] >= 12:
            # Measured on NVIDIA RTX PRO 4500 Blackwell (sm_120, 99 KiB SMEM).
            if prec == "tf32":
                return (32, 64, 2, 1) if seq_len <= 256 else (64, 32, 4, 2)
            if seq_len <= 256:
                return (32, 32, 2, 2)
            if seq_len <= 512:
                return (64, 128, 4, 2)
            return (64, 64, 4, 2)
        if seq_len <= 512:
            return (32, 64, 2, 2 if prec == "bf16" else 1)
        if prec == "bf16":
            return (64, 128, 4, 1)
        return (64, 64, 4, 1)
    if prec == "ieee":
        return (64, 32, 4, 2)
    if seq_len <= 512:
        return (32, 64, 2, 2)
    return (64, 128, 4, 1)


class _PackedWeight:
    __slots__ = ("w32", "w16")

    def __init__(self, w_out_in: torch.Tensor, use_bf16: bool) -> None:
        w = w_out_in.detach().float().contiguous()
        self.w16 = w.to(torch.bfloat16) if use_bf16 else None
        self.w32 = None if use_bf16 else w


def _mm(
    x: torch.Tensor,
    w: _PackedWeight,
    prec: str,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if prec == "bf16":
        if out_dtype == torch.bfloat16:
            return torch.mm(x, w.w16.t())
        return torch.mm(x, w.w16.t(), out_dtype=torch.float32)
    matmul_backend = torch.backends.cuda.matmul
    if hasattr(matmul_backend, "fp32_precision"):
        target_prec = "tf32" if prec == "tf32" else "ieee"
        prev_prec = matmul_backend.fp32_precision
        changed = prev_prec != target_prec
        if changed:
            matmul_backend.fp32_precision = target_prec
        try:
            y = torch.mm(x if x.dtype == torch.float32 else x.float(), w.w32.t())
        finally:
            if changed:
                matmul_backend.fp32_precision = prev_prec
    else:
        want_tf32 = prec == "tf32"
        prev_tf32 = matmul_backend.allow_tf32
        changed = prev_tf32 != want_tf32
        if changed:
            matmul_backend.allow_tf32 = want_tf32
        try:
            y = torch.mm(x if x.dtype == torch.float32 else x.float(), w.w32.t())
        finally:
            if changed:
                matmul_backend.allow_tf32 = prev_tf32
    return y if out_dtype == torch.float32 else y.to(out_dtype)


@dataclass
class PackedDiTWeights:
    """Packed weights for a BoltzGen token DiffusionTransformer."""

    device: torch.device
    prec: str
    L: int
    H: int
    HD: int
    D: int
    HID: int
    inf: float
    scale: float
    eps: float
    w_qkvg: list[_PackedWeight]
    bq: list[torch.Tensor]
    w_o: list[_PackedWeight]
    w_tri: list[_PackedWeight]
    w_b2a: list[_PackedWeight]
    bcs_a: list[torch.Tensor]
    bcs_t: list[torch.Tensor]
    bog_a: list[torch.Tensor]
    bog_t: list[torch.Tensor]
    w_cs: _PackedWeight
    w_og: _PackedWeight
    ver: tuple = ()


def dit_supported(tt: torch.nn.Module, device: torch.device) -> bool:
    """Return True if ``tt`` (a token DiffusionTransformer) can use fused DiT kernels."""
    if tt.training or not supports_triton_cuda(device, min_cc=8):
        return False
    layers = getattr(tt, "layers", None)
    if not layers or len(layers) == 0:
        return False
    ly0 = layers[0]
    attn0 = getattr(ly0, "pair_bias_attn", None)
    if attn0 is None or getattr(attn0, "use_qk_norm", False):
        return False
    if getattr(attn0, "compute_pair_bias", True):
        return False
    if int(attn0.head_dim) != 48:
        return False
    if not isinstance(getattr(ly0, "post_lnorm", None), torch.nn.Identity):
        return False
    if getattr(attn0.proj_q, "bias", None) is None:
        return False
    for ly in layers:
        if getattr(ly.pair_bias_attn, "use_qk_norm", False):
            return False
        if not isinstance(ly.post_lnorm, torch.nn.Identity):
            return False
    return True


def _choose_prec(device: torch.device) -> str:
    return detect_gpu_profile(device).diffusion_prec


def _dit_weight_version(tt: torch.nn.Module) -> Optional[tuple]:
    entries = []
    for p in tt.parameters():
        if p.is_inference():
            return None
        entries.append((p.data_ptr(), p._version, p.dtype, p.device))
    return tuple(entries)


def get_packed_dit_weights(
    tt: torch.nn.Module, device: torch.device, *, prec: Optional[str] = None
) -> PackedDiTWeights:
    """Return cached packed weights on ``tt``, rebuilding if absent, modified, or moved."""
    cached: Optional[PackedDiTWeights] = getattr(tt, "_fast_dit_weights", None)
    prec = prec if prec is not None else _choose_prec(device)
    ver = _dit_weight_version(tt)
    if (
        ver is not None
        and cached is not None
        and cached.device == device
        and cached.prec == prec
        and cached.ver == ver
    ):
        return cached
    layers = tt.layers
    L = len(layers)
    attn0 = layers[0].pair_bias_attn
    H = int(attn0.num_heads)
    HD = int(attn0.head_dim)
    D = int(attn0.c_s)
    HID = int(layers[0].transition.b_to_a.in_features)
    use_bf16 = prec == "bf16"
    with torch.no_grad():
        w_qkvg: list[_PackedWeight] = []
        bq: list[torch.Tensor] = []
        w_o: list[_PackedWeight] = []
        w_tri: list[_PackedWeight] = []
        w_b2a: list[_PackedWeight] = []
        cs_rows: list[torch.Tensor] = []
        og_rows: list[torch.Tensor] = []
        bcs_a: list[torch.Tensor] = []
        bcs_t: list[torch.Tensor] = []
        bog_a: list[torch.Tensor] = []
        bog_t: list[torch.Tensor] = []
        for ly in layers:
            attn = ly.pair_bias_attn
            tr = ly.transition
            w_qkvg.append(
                _PackedWeight(
                    torch.cat(
                        [
                            attn.proj_q.weight,
                            attn.proj_k.weight,
                            attn.proj_v.weight,
                            attn.proj_g.weight,
                        ],
                        dim=0,
                    ),
                    use_bf16,
                )
            )
            bq.append(attn.proj_q.bias.detach().float().contiguous())
            w_o.append(_PackedWeight(attn.proj_o.weight, use_bf16))
            w_tri.append(
                _PackedWeight(
                    torch.cat([tr.swish_gate[0].weight, tr.a_to_b.weight], dim=0),
                    use_bf16,
                )
            )
            w_b2a.append(_PackedWeight(tr.b_to_a.weight, use_bf16))
            wa = ly.adaln.s_norm.weight.detach().float()
            wt = tr.adaln.s_norm.weight.detach().float()
            cs_rows.extend(
                [
                    ly.adaln.s_scale.weight.detach().float() * wa[None, :],
                    ly.adaln.s_bias.weight.detach().float() * wa[None, :],
                    tr.adaln.s_scale.weight.detach().float() * wt[None, :],
                    tr.adaln.s_bias.weight.detach().float() * wt[None, :],
                ]
            )
            bcs_a.append(ly.adaln.s_scale.bias.detach().float().contiguous())
            bcs_t.append(tr.adaln.s_scale.bias.detach().float().contiguous())
            og_rows.extend(
                [
                    ly.output_projection_linear.weight.detach().float(),
                    tr.output_projection[0].weight.detach().float(),
                ]
            )
            bog_a.append(ly.output_projection_linear.bias.detach().float().contiguous())
            bog_t.append(tr.output_projection[0].bias.detach().float().contiguous())
        w_cs = _PackedWeight(torch.cat(cs_rows, dim=0), use_bf16)
        w_og = _PackedWeight(torch.cat(og_rows, dim=0), use_bf16)
    packed = PackedDiTWeights(
        device=device,
        prec=prec,
        L=L,
        H=H,
        HD=HD,
        D=D,
        HID=HID,
        inf=float(attn0.inf),
        scale=1.0 / (HD**0.5),
        eps=float(layers[0].adaln.a_norm.eps),
        w_qkvg=w_qkvg,
        bq=bq,
        w_o=w_o,
        w_tri=w_tri,
        w_b2a=w_b2a,
        bcs_a=bcs_a,
        bcs_t=bcs_t,
        bog_a=bog_a,
        bog_t=bog_t,
        w_cs=w_cs,
        w_og=w_og,
        ver=ver if ver is not None else (),
    )
    if ver is not None:
        tt._fast_dit_weights = packed
    return packed


def invalidate_dit_cache(tt: torch.nn.Module) -> None:
    """Clear packed DiT weights on ``tt`` (must be called after weight swaps)."""
    if hasattr(tt, "_fast_dit_weights"):
        tt._fast_dit_weights = None


def prepare_token_bias(
    token_trans_bias: torch.Tensor,
    token_pad_mask: torch.Tensor,
    weights: PackedDiTWeights,
) -> Optional[torch.Tensor]:
    """Pack ``[1, N, N, L*H]`` pair bias + key mask into ``[L, H, N, N]`` once per sample()."""
    if token_trans_bias.shape[0] != 1:
        return None
    N = int(token_trans_bias.shape[1])
    dt = torch.bfloat16 if weights.prec == "bf16" else torch.float32
    with torch.no_grad():
        zv = token_trans_bias.view(1, N, N, weights.L, weights.H).permute(
            3, 0, 4, 1, 2
        )[:, 0]
        mterm = (1.0 - token_pad_mask[0].float())[None, None, :] * (-weights.inf)
        pb = torch.empty(
            (weights.L, weights.H, N, N), dtype=dt, device=token_trans_bias.device
        )
        for layer_idx in range(weights.L):
            pb[layer_idx] = (zv[layer_idx].float() + mterm).to(dt)
    return pb


def fused_dit_forward(
    weights: PackedDiTWeights,
    a: torch.Tensor,
    s: torch.Tensor,
    pb: torch.Tensor,
    *,
    s_to_a: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run all L token DiffusionTransformer layers with fused Triton + cuBLAS ops.

    Supports both full conditioning ``s [Bm, N, D]`` and deduplicated conditioning
    ``s [B, N, D]`` where ``Bm = B * cmult`` (e.g. ``B = 1, cmult = multiplicity``).
    When ``s_to_a`` (same batch shape as ``s``) is supplied, fuses ``a + s_to_a``
    into the layer-0 AdaLN kernel.
    """
    with torch.cuda.device(a.device):
        return _fused_dit_forward_impl(weights, a, s, pb, s_to_a=s_to_a)


def _fused_dit_forward_impl(
    weights: PackedDiTWeights,
    a: torch.Tensor,
    s: torch.Tensor,
    pb: torch.Tensor,
    *,
    s_to_a: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    Bm, N, D = a.shape
    Bs = int(s.shape[0])
    cmult = Bm // Bs
    assert Bs * cmult == Bm and D == weights.D
    prec = weights.prec
    gin = torch.bfloat16 if prec == "bf16" else torch.float32
    out_bf16 = gin == torch.bfloat16
    M = Bm * N
    Ms = Bs * N
    x = a.reshape(M, D).float().contiguous()
    s2 = s.reshape(Ms, D).float().contiguous()
    eps = weights.eps
    BD = triton.next_power_of_2(D)
    BH = triton.next_power_of_2(weights.HID)
    nw_d = _nw(D)
    nw_h = _nw(weights.HID)

    # Conditioning for ALL L layers on deduplicated Ms rows: 2 GEMMs total.
    sn = torch.empty((Ms, D), device=x.device, dtype=gin)
    _ln_kernel[(Ms,)](
        s2,
        s2,
        s2,
        sn,
        D=D,
        BD=BD,
        eps=eps,
        sx=s2.stride(0),
        so=sn.stride(0),
        HAS_W=False,
        HAS_B=False,
        OUT_BF16=out_bf16,
        num_warps=nw_d,
    )
    cs = _mm(sn, weights.w_cs, prec, out_dtype=torch.float32)  # [Ms, L*4D]
    s_in = s2.to(gin) if out_bf16 else s2
    og = _mm(s_in, weights.w_og, prec, out_dtype=torch.float32)  # [Ms, L*2D]

    xin = torch.empty((M, D), device=x.device, dtype=gin)
    if s_to_a is not None:
        sa2 = s_to_a.reshape(Ms, D).float().contiguous()
        x_init = torch.empty_like(x)
        _adaln_kernel[(M,)](
            x,
            sa2,
            cs[:, 0:D],
            cs[:, D : 2 * D],
            weights.bcs_a[0],
            x_init,
            xin,
            N,
            cmult,
            D=D,
            BD=BD,
            eps=eps,
            sx=x.stride(0),
            ssa=sa2.stride(0),
            scs=cs.stride(0),
            sch=cs.stride(0),
            sxo=x_init.stride(0),
            so=xin.stride(0),
            ADD_SA=True,
            OUT_BF16=out_bf16,
            num_warps=nw_d,
        )
        x = x_init
    else:
        _adaln_kernel[(M,)](
            x,
            x,
            cs[:, 0:D],
            cs[:, D : 2 * D],
            weights.bcs_a[0],
            x,
            xin,
            N,
            cmult,
            D=D,
            BD=BD,
            eps=eps,
            sx=x.stride(0),
            ssa=x.stride(0),
            scs=cs.stride(0),
            sch=cs.stride(0),
            sxo=x.stride(0),
            so=xin.stride(0),
            ADD_SA=False,
            OUT_BF16=out_bf16,
            num_warps=nw_d,
        )

    profile = detect_gpu_profile(x.device)
    BQ, BKV, nw_attn, ns_attn = _flash_cfg(
        N, prec, low_smem=profile.low_smem, cc=profile.cc
    )
    PREC = 3 if prec == "bf16" else (1 if prec == "tf32" else 0)
    HID = weights.HID
    grid_attn = (triton.cdiv(N, BQ), weights.H, Bm)

    for layer_idx in range(weights.L):
        c0 = layer_idx * 4 * D
        g0 = layer_idx * 2 * D
        qkvg = _mm(xin, weights.w_qkvg[layer_idx], prec, out_dtype=gin)
        ctx = torch.empty((M, D), device=x.device, dtype=gin)
        _flash_bias_kernel[grid_attn](
            qkvg,
            weights.bq[layer_idx],
            pb[layer_idx],
            ctx,
            N,
            qkvg.stride(0),
            pb.stride(1),
            pb.stride(2),
            ctx.stride(0),
            float(weights.scale),
            H=weights.H,
            HD=weights.HD,
            D=D,
            PREC=PREC,
            OUT_BF16=out_bf16,
            BQ=BQ,
            BKV=BKV,
            num_warps=nw_attn,
            num_stages=ns_attn,
        )
        o = _mm(ctx, weights.w_o[layer_idx], prec, out_dtype=torch.float32)
        x_new = torch.empty_like(x)
        xin = torch.empty((M, D), device=x.device, dtype=gin)
        _gate_res_adaln_kernel[(M,)](
            x,
            o,
            og[:, g0 : g0 + D],
            weights.bog_a[layer_idx],
            x_new,
            cs[:, c0 + 2 * D : c0 + 3 * D],
            cs[:, c0 + 3 * D : c0 + 4 * D],
            weights.bcs_t[layer_idx],
            xin,
            N,
            cmult,
            D=D,
            BD=BD,
            eps=eps,
            sx=x.stride(0),
            sy=o.stride(0),
            sog=og.stride(0),
            sxo=x_new.stride(0),
            scs=cs.stride(0),
            sch=cs.stride(0),
            sao=xin.stride(0),
            HAS_ADALN=True,
            OUT_BF16=out_bf16,
            num_warps=nw_d,
        )
        x = x_new

        tri = _mm(xin, weights.w_tri[layer_idx], prec, out_dtype=gin)
        h = torch.empty((M, HID), device=x.device, dtype=gin)
        _swiglu_ab_kernel[(M,)](
            tri,
            h,
            HID=HID,
            BH=BH,
            st=tri.stride(0),
            so=h.stride(0),
            OUT_BF16=out_bf16,
            num_warps=nw_h,
        )
        o = _mm(h, weights.w_b2a[layer_idx], prec, out_dtype=torch.float32)
        x_new = torch.empty_like(x)
        if layer_idx + 1 < weights.L:
            c1 = (layer_idx + 1) * 4 * D
            xin = torch.empty((M, D), device=x.device, dtype=gin)
            _gate_res_adaln_kernel[(M,)](
                x,
                o,
                og[:, g0 + D : g0 + 2 * D],
                weights.bog_t[layer_idx],
                x_new,
                cs[:, c1 : c1 + D],
                cs[:, c1 + D : c1 + 2 * D],
                weights.bcs_a[layer_idx + 1],
                xin,
                N,
                cmult,
                D=D,
                BD=BD,
                eps=eps,
                sx=x.stride(0),
                sy=o.stride(0),
                sog=og.stride(0),
                sxo=x_new.stride(0),
                scs=cs.stride(0),
                sch=cs.stride(0),
                sao=xin.stride(0),
                HAS_ADALN=True,
                OUT_BF16=out_bf16,
                num_warps=nw_d,
            )
        else:
            _gate_res_adaln_kernel[(M,)](
                x,
                o,
                og[:, g0 + D : g0 + 2 * D],
                weights.bog_t[layer_idx],
                x_new,
                cs,
                cs,
                weights.bcs_a[0],
                xin,
                N,
                cmult,
                D=D,
                BD=BD,
                eps=eps,
                sx=x.stride(0),
                sy=o.stride(0),
                sog=og.stride(0),
                sxo=x_new.stride(0),
                scs=cs.stride(0),
                sch=cs.stride(0),
                sao=xin.stride(0),
                HAS_ADALN=False,
                OUT_BF16=out_bf16,
                num_warps=nw_d,
            )
        x = x_new

    return x.view(Bm, N, D).to(a.dtype)
