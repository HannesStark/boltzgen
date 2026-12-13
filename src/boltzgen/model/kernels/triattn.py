# Copyright 2026 Anthropic, PBC.
# SPDX-License-Identifier: Apache-2.0
"""Flash triangle attention with pair bias (Triton, inference forward).

Adapted from Anthropic's public optimization kit
(``common/opt_core/opt_core/kernels/flash_triattn.py``). Drop-in replacement for
``cuequivariance_torch.primitives.triangle.triangle_attention`` that avoids
short-sequence PyTorch fallback and generic FP32-bias copies on Ampere/Hopper/Blackwell.

See ``NOTICE.md`` and ``LICENSE.anthropic`` for provenance and licensing.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from boltzgen.model.kernels import (
    detect_gpu_profile,
    supports_triton_cuda,
    triton_available,
)

_SUPPORTED_D = (16, 32, 64, 128)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_CONFIG_TABLE: Dict[int, Dict[str, int]] = {
    16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
    32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
    64: dict(BLOCK_M=64, BLOCK_N=64, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
    128: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
}
_CONFIG_TABLE_F32: Dict[int, Dict[str, int]] = {
    16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
    32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
    64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
    128: dict(BLOCK_M=32, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
}
_SAFE_SINGLE_STAGE: Dict[str, Dict[int, Dict[str, int]]] = {
    "16bit": {
        16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        128: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=1, ORDER=0),
    },
    "fp32": {
        16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=1, ORDER=0),
        128: dict(BLOCK_M=32, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=1, ORDER=0),
    },
}
# Tuned for GPUs with ~99-100 KiB opt-in shared memory per block
# (Ampere sm_86 A10G/RTX 3090, Ada sm_89 L4/L40S/RTX 4090, Blackwell sm_120).
_CONFIG_TABLE_LOW_SMEM: Dict[str, Dict[int, Dict[str, int]]] = {
    "16bit": {
        16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
        32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
        64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        128: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=1, ORDER=0),
    },
    "fp32": {
        16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
        32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
        64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
        128: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
    },
}
_CONFIG_BY_CC: Dict[Tuple[int, int], Dict[str, Dict[int, Dict[str, int]]]] = {
    (8, 0): {
        "16bit": {
            32: dict(BLOCK_M=64, BLOCK_N=64, ROWS=1, num_warps=4, num_stages=3, ORDER=0),
            16: dict(BLOCK_M=64, BLOCK_N=64, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
        }
    },
    # Measured on NVIDIA A10G (sm_86, 99 KiB SMEM); D=32 uses stages=2 for SK < 200.
    (8, 6): {
        "16bit": {
            32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
        }
    },
    # Measured on NVIDIA L4 (sm_89, 99 KiB SMEM); D=32 switches to stages=2 for SK > 256.
    (8, 9): {
        "16bit": {
            16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
            32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            128: dict(BLOCK_M=64, BLOCK_N=64, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
        }
    },
    (10, 0): {
        "16bit": {
            32: dict(BLOCK_M=128, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            16: dict(BLOCK_M=64, BLOCK_N=64, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        },
        "fp32": {
            32: dict(BLOCK_M=128, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            16: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=1, ORDER=0),
        },
    },
    (10, 3): {
        "16bit": {
            32: dict(BLOCK_M=128, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            16: dict(BLOCK_M=64, BLOCK_N=64, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        },
        "fp32": {
            32: dict(BLOCK_M=128, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            16: dict(BLOCK_M=128, BLOCK_N=64, ROWS=2, num_warps=4, num_stages=1, ORDER=0),
        },
    },
    # Measured on NVIDIA RTX PRO 4500 Blackwell (sm_120, 99 KiB SMEM).
    (12, 0): {
        "16bit": {
            16: dict(BLOCK_M=128, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            32: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0),
            64: dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0),
            128: dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0),
        }
    },
}

_SAFE_KEYS: set[tuple[int, str, int]] = set()
_ONES: Dict[torch.device, torch.Tensor] = {}

if triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _bias_prep(
        Bias,
        Out32,
        Out16,
        Flags,
        sbb,
        sbh,
        sbq,
        sbk,
        H,
        SQ,
        SK,
        SKp,
        NQB,
        PB: tl.constexpr,
        PK: tl.constexpr,
        MAKE16: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)
        rows = pid_q * PB + tl.arange(0, PB)
        rmask = rows < SQ
        src = Bias + b * sbb + h * sbh
        dst = pid_bh.to(tl.int64) * SQ * SKp
        nbad = tl.zeros([PB], dtype=tl.int32)
        for k0 in range(0, SK, PK):
            cols = k0 + tl.arange(0, PK)
            m2 = rmask[:, None] & (cols < SK)[None, :]
            w2 = rmask[:, None] & (cols < SKp)[None, :]
            x = tl.load(
                src + rows[:, None] * sbq + cols[None, :] * sbk, mask=m2, other=0.0
            ).to(tl.float32)
            o = dst + rows[:, None] * SKp + cols[None, :]
            tl.store(Out32 + o, x, mask=w2)
            if MAKE16:
                x16 = x.to(Out16.dtype.element_ty)
                tl.store(Out16 + o, x16, mask=w2)
                nbad += tl.sum((x16.to(tl.float32) != x).to(tl.int32), 1)
        if MAKE16:
            ok = (tl.sum(nbad, 0) == 0).to(tl.int32)
            tl.store(Flags + pid_bh * NQB + pid_q, ok)

    @triton.jit
    def _row_step(
        acc,
        m_i,
        l_i,
        q,
        k_base,
        v_base,
        m_base,
        k_lo,
        v_lo,
        m_lo,
        k_off,
        v_off,
        m_off,
        s_bias,
        kvm,
        qk_scale,
        MASK_N: tl.constexpr,
        APPLY_MASK: tl.constexpr,
        IP: tl.constexpr,
    ):
        if MASK_N:
            k = tl.load(k_base + k_lo + k_off, mask=kvm[:, None], other=0.0)
            v = tl.load(v_base + v_lo + v_off, mask=kvm[:, None], other=0.0)
        else:
            k = tl.load(k_base + k_lo + k_off)
            v = tl.load(v_base + v_lo + v_off)
        s = tl.dot(q, tl.trans(k), input_precision=IP)
        s = s * qk_scale + s_bias
        if APPLY_MASK:
            if MASK_N:
                mk = tl.load(m_base + m_lo + m_off, mask=kvm, other=1)
            else:
                mk = tl.load(m_base + m_lo + m_off)
            s = tl.where(mk[None, :] != 0, s, -1.0e9)
        if MASK_N:
            s = tl.where(kvm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_new = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc, input_precision=IP)
        return acc, m_new, l_new

    @triton.jit
    def _attend(
        q0,
        q1,
        q2,
        q3,
        kb0,
        kb1,
        kb2,
        kb3,
        vb0,
        vb1,
        vb2,
        vb3,
        mb0,
        mb1,
        mb2,
        mb3,
        bias_bh,
        b_off,
        k_off,
        v_off,
        m_off,
        offs_n,
        skk,
        svk,
        smk,
        sbq,
        SEQ_K,
        qk_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS: tl.constexpr,
        APPLY_MASK: tl.constexpr,
        IP: tl.constexpr,
    ):
        acc0 = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        m0 = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l0 = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc1 = acc0
        m1 = m0
        l1 = l0
        acc2 = acc0
        m2 = m0
        l2 = l0
        acc3 = acc0
        m3 = m0
        l3 = l0
        kv_all = offs_n < BLOCK_N
        hi = (SEQ_K // BLOCK_N) * BLOCK_N
        for start_n in range(0, hi, BLOCK_N):
            s_bias = tl.load(bias_bh + start_n + b_off).to(tl.float32)
            k_lo = start_n * skk
            v_lo = start_n * svk
            m_lo = start_n * smk
            acc0, m0, l0 = _row_step(
                acc0,
                m0,
                l0,
                q0,
                kb0,
                vb0,
                mb0,
                k_lo,
                v_lo,
                m_lo,
                k_off,
                v_off,
                m_off,
                s_bias,
                kv_all,
                qk_scale,
                MASK_N=False,
                APPLY_MASK=APPLY_MASK,
                IP=IP,
            )
            if ROWS >= 2:
                acc1, m1, l1 = _row_step(
                    acc1,
                    m1,
                    l1,
                    q1,
                    kb1,
                    vb1,
                    mb1,
                    k_lo,
                    v_lo,
                    m_lo,
                    k_off,
                    v_off,
                    m_off,
                    s_bias,
                    kv_all,
                    qk_scale,
                    MASK_N=False,
                    APPLY_MASK=APPLY_MASK,
                    IP=IP,
                )
            if ROWS >= 4:
                acc2, m2, l2 = _row_step(
                    acc2,
                    m2,
                    l2,
                    q2,
                    kb2,
                    vb2,
                    mb2,
                    k_lo,
                    v_lo,
                    m_lo,
                    k_off,
                    v_off,
                    m_off,
                    s_bias,
                    kv_all,
                    qk_scale,
                    MASK_N=False,
                    APPLY_MASK=APPLY_MASK,
                    IP=IP,
                )
                acc3, m3, l3 = _row_step(
                    acc3,
                    m3,
                    l3,
                    q3,
                    kb3,
                    vb3,
                    mb3,
                    k_lo,
                    v_lo,
                    m_lo,
                    k_off,
                    v_off,
                    m_off,
                    s_bias,
                    kv_all,
                    qk_scale,
                    MASK_N=False,
                    APPLY_MASK=APPLY_MASK,
                    IP=IP,
                )
        if hi < SEQ_K:
            kvm = (hi + offs_n) < SEQ_K
            s_bias = tl.load(
                bias_bh + hi + b_off, mask=kvm[None, :], other=0.0
            ).to(tl.float32)
            k_lo = hi * skk
            v_lo = hi * svk
            m_lo = hi * smk
            acc0, m0, l0 = _row_step(
                acc0,
                m0,
                l0,
                q0,
                kb0,
                vb0,
                mb0,
                k_lo,
                v_lo,
                m_lo,
                k_off,
                v_off,
                m_off,
                s_bias,
                kvm,
                qk_scale,
                MASK_N=True,
                APPLY_MASK=APPLY_MASK,
                IP=IP,
            )
            if ROWS >= 2:
                acc1, m1, l1 = _row_step(
                    acc1,
                    m1,
                    l1,
                    q1,
                    kb1,
                    vb1,
                    mb1,
                    k_lo,
                    v_lo,
                    m_lo,
                    k_off,
                    v_off,
                    m_off,
                    s_bias,
                    kvm,
                    qk_scale,
                    MASK_N=True,
                    APPLY_MASK=APPLY_MASK,
                    IP=IP,
                )
            if ROWS >= 4:
                acc2, m2, l2 = _row_step(
                    acc2,
                    m2,
                    l2,
                    q2,
                    kb2,
                    vb2,
                    mb2,
                    k_lo,
                    v_lo,
                    m_lo,
                    k_off,
                    v_off,
                    m_off,
                    s_bias,
                    kvm,
                    qk_scale,
                    MASK_N=True,
                    APPLY_MASK=APPLY_MASK,
                    IP=IP,
                )
                acc3, m3, l3 = _row_step(
                    acc3,
                    m3,
                    l3,
                    q3,
                    kb3,
                    vb3,
                    mb3,
                    k_lo,
                    v_lo,
                    m_lo,
                    k_off,
                    v_off,
                    m_off,
                    s_bias,
                    kvm,
                    qk_scale,
                    MASK_N=True,
                    APPLY_MASK=APPLY_MASK,
                    IP=IP,
                )
        return acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3

    @triton.jit
    def _flash_triattn_fwd(
        Q,
        K,
        V,
        Bias32,
        Bias16,
        Flags,
        Mask,
        Out,
        sqb,
        sqi,
        sqh,
        sqq,
        skb,
        ski,
        skh,
        skk,
        svb,
        svi,
        svh,
        svk,
        sbb,
        sbh,
        sbq,
        smb,
        smi,
        smk,
        sob,
        soi,
        soh,
        soq,
        N_ROWS,
        SEQ_Q,
        SEQ_K,
        H,
        n_flags,
        qk_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BIAS16: tl.constexpr,
        ORDER: tl.constexpr,
        MSCAN: tl.constexpr,
        NFLAG: tl.constexpr,
        IP: tl.constexpr,
    ):
        if ORDER == 0:
            pid_q = tl.program_id(0)
            pid_r = tl.program_id(1)
        else:
            pid_r = tl.program_id(0)
            pid_q = tl.program_id(1)
        pid_bh = tl.program_id(2)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        offs_m = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_mc = tl.minimum(offs_m, SEQ_Q - 1)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        k_off = offs_n[:, None] * skk + offs_d[None, :]
        v_off = offs_n[:, None] * svk + offs_d[None, :]
        m_off = offs_n * smk
        b_off = offs_mc[:, None] * sbq + offs_n[None, :]
        q_off = offs_mc[:, None] * sqq + offs_d[None, :]
        bias32_bh = Bias32 + b * sbb + h * sbh
        bias16_bh = Bias16 + b * sbb + h * sbh

        r0 = pid_r * ROWS
        i0 = tl.minimum(r0 + 0, N_ROWS - 1).to(tl.int64)
        q0 = tl.load(Q + b * sqb + i0 * sqi + h * sqh + q_off)
        kb0 = K + b * skb + i0 * ski + h * skh
        vb0 = V + b * svb + i0 * svi + h * svh
        mb0 = Mask + b * smb + i0 * smi
        q1 = q0
        kb1 = kb0
        vb1 = vb0
        mb1 = mb0
        q2 = q0
        kb2 = kb0
        vb2 = vb0
        mb2 = mb0
        q3 = q0
        kb3 = kb0
        vb3 = vb0
        mb3 = mb0
        if ROWS >= 2:
            i1 = tl.minimum(r0 + 1, N_ROWS - 1).to(tl.int64)
            q1 = tl.load(Q + b * sqb + i1 * sqi + h * sqh + q_off)
            kb1 = K + b * skb + i1 * ski + h * skh
            vb1 = V + b * svb + i1 * svi + h * svh
            mb1 = Mask + b * smb + i1 * smi
        if ROWS >= 4:
            i2 = tl.minimum(r0 + 2, N_ROWS - 1).to(tl.int64)
            q2 = tl.load(Q + b * sqb + i2 * sqi + h * sqh + q_off)
            kb2 = K + b * skb + i2 * ski + h * skh
            vb2 = V + b * svb + i2 * svi + h * svh
            mb2 = Mask + b * smb + i2 * smi
            i3 = tl.minimum(r0 + 3, N_ROWS - 1).to(tl.int64)
            q3 = tl.load(Q + b * sqb + i3 * sqi + h * sqh + q_off)
            kb3 = K + b * skb + i3 * ski + h * skh
            vb3 = V + b * svb + i3 * svi + h * svh
            mb3 = Mask + b * smb + i3 * smi

        use16 = False
        if BIAS16:
            foffs = tl.arange(0, NFLAG)
            fmin = tl.min(tl.load(Flags + foffs, mask=foffs < n_flags, other=1), 0)
            use16 = fmin != 0

        all_unmasked = True
        if HAS_MASK:
            soff = tl.arange(0, MSCAN)
            mmin = tl.min(
                tl.load(mb0 + soff * smk, mask=soff < SEQ_K, other=1).to(tl.int32), 0
            )
            for ms in range(MSCAN, SEQ_K, MSCAN):
                mmin = tl.minimum(
                    mmin,
                    tl.min(
                        tl.load(
                            mb0 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1
                        ).to(tl.int32),
                        0,
                    ),
                )
            if ROWS >= 2:
                for ms in range(0, SEQ_K, MSCAN):
                    mmin = tl.minimum(
                        mmin,
                        tl.min(
                            tl.load(
                                mb1 + (ms + soff) * smk,
                                mask=(ms + soff) < SEQ_K,
                                other=1,
                            ).to(tl.int32),
                            0,
                        ),
                    )
            if ROWS >= 4:
                for ms in range(0, SEQ_K, MSCAN):
                    mmin = tl.minimum(
                        mmin,
                        tl.min(
                            tl.load(
                                mb2 + (ms + soff) * smk,
                                mask=(ms + soff) < SEQ_K,
                                other=1,
                            ).to(tl.int32),
                            0,
                        ),
                    )
                    mmin = tl.minimum(
                        mmin,
                        tl.min(
                            tl.load(
                                mb3 + (ms + soff) * smk,
                                mask=(ms + soff) < SEQ_K,
                                other=1,
                            ).to(tl.int32),
                            0,
                        ),
                    )
            all_unmasked = mmin != 0

        if all_unmasked:
            if use16:
                acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                    q0,
                    q1,
                    q2,
                    q3,
                    kb0,
                    kb1,
                    kb2,
                    kb3,
                    vb0,
                    vb1,
                    vb2,
                    vb3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    bias16_bh,
                    b_off,
                    k_off,
                    v_off,
                    m_off,
                    offs_n,
                    skk,
                    svk,
                    smk,
                    sbq,
                    SEQ_K,
                    qk_scale,
                    HEAD_DIM=HEAD_DIM,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    ROWS=ROWS,
                    APPLY_MASK=False,
                    IP=IP,
                )
            else:
                acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                    q0,
                    q1,
                    q2,
                    q3,
                    kb0,
                    kb1,
                    kb2,
                    kb3,
                    vb0,
                    vb1,
                    vb2,
                    vb3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    bias32_bh,
                    b_off,
                    k_off,
                    v_off,
                    m_off,
                    offs_n,
                    skk,
                    svk,
                    smk,
                    sbq,
                    SEQ_K,
                    qk_scale,
                    HEAD_DIM=HEAD_DIM,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    ROWS=ROWS,
                    APPLY_MASK=False,
                    IP=IP,
                )
        else:
            if use16:
                acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                    q0,
                    q1,
                    q2,
                    q3,
                    kb0,
                    kb1,
                    kb2,
                    kb3,
                    vb0,
                    vb1,
                    vb2,
                    vb3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    bias16_bh,
                    b_off,
                    k_off,
                    v_off,
                    m_off,
                    offs_n,
                    skk,
                    svk,
                    smk,
                    sbq,
                    SEQ_K,
                    qk_scale,
                    HEAD_DIM=HEAD_DIM,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    ROWS=ROWS,
                    APPLY_MASK=True,
                    IP=IP,
                )
            else:
                acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                    q0,
                    q1,
                    q2,
                    q3,
                    kb0,
                    kb1,
                    kb2,
                    kb3,
                    vb0,
                    vb1,
                    vb2,
                    vb3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    bias32_bh,
                    b_off,
                    k_off,
                    v_off,
                    m_off,
                    offs_n,
                    skk,
                    svk,
                    smk,
                    sbq,
                    SEQ_K,
                    qk_scale,
                    HEAD_DIM=HEAD_DIM,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    ROWS=ROWS,
                    APPLY_MASK=True,
                    IP=IP,
                )

        row_ok = (offs_m < SEQ_Q)[:, None]
        o_off = offs_mc[:, None] * soq + offs_d[None, :]
        o_bh = Out + b * sob + h * soh
        tl.store(
            o_bh + i0 * soi + o_off,
            (acc0 / l0[:, None]).to(Out.dtype.element_ty),
            mask=row_ok,
        )
        if ROWS >= 2:
            tl.store(
                o_bh + i1 * soi + o_off,
                (acc1 / l1[:, None]).to(Out.dtype.element_ty),
                mask=row_ok & ((r0 + 1) < N_ROWS),
            )
        if ROWS >= 4:
            tl.store(
                o_bh + i2 * soi + o_off,
                (acc2 / l2[:, None]).to(Out.dtype.element_ty),
                mask=row_ok & ((r0 + 2) < N_ROWS),
            )
            tl.store(
                o_bh + i3 * soi + o_off,
                (acc3 / l3[:, None]).to(Out.dtype.element_ty),
                mask=row_ok & ((r0 + 3) < N_ROWS),
            )


def _ensure_dims(t: torch.Tensor, n: int) -> torch.Tensor:
    while t.dim() < n:
        t = t.unsqueeze(0)
    return t


def _pick_config(
    D: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    seq_k: Optional[int] = None,
) -> Dict[str, int]:
    dclass = "fp32" if dtype == torch.float32 else "16bit"
    dev_idx = device.index if device.index is not None else -1
    if (dev_idx, dclass, D) in _SAFE_KEYS:
        return dict(_SAFE_SINGLE_STAGE[dclass][D])
    profile = detect_gpu_profile(device)
    by_cc = _CONFIG_BY_CC.get(profile.cc, {}).get(dclass, {})
    if D in by_cc:
        cfg = dict(by_cc[D])
        if (
            profile.cc == (8, 6)
            and dclass == "16bit"
            and D == 32
            and seq_k is not None
            and seq_k < 200
        ):
            cfg["num_stages"] = 2
        elif (
            profile.cc == (8, 9)
            and dclass == "16bit"
            and D == 32
            and seq_k is not None
            and seq_k > 256
        ):
            cfg["num_stages"] = 2
        return cfg
    if profile.low_smem:
        return dict(_CONFIG_TABLE_LOW_SMEM[dclass][D])
    if dtype == torch.float32:
        return dict(_CONFIG_TABLE_F32[D])
    return dict(_CONFIG_TABLE[D])


def _validate_triattn_operands(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Return an error message if operands violate Triton triangle-attention contracts."""
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda):
        return "all operands must be CUDA tensors"
    if (
        k.device != q.device
        or v.device != q.device
        or bias.device != q.device
        or (mask is not None and mask.device != q.device)
    ):
        return "all operands must reside on the same CUDA device"
    if q.dim() > 5 or k.dim() != q.dim() or v.dim() != q.dim():
        return f"incompatible q/k/v ranks: {q.dim()}, {k.dim()}, {v.dim()}"
    if bias.dim() > 5 or (mask is not None and mask.dim() > 5):
        return "bias and mask must have rank <= 5"
    q5, k5, v5, b5 = (
        _ensure_dims(q, 5),
        _ensure_dims(k, 5),
        _ensure_dims(v, 5),
        _ensure_dims(bias, 5),
    )
    B, N, H, SQ, D = map(int, q5.shape)
    SK = int(k5.shape[3])
    if SQ < 1 or SK < 1:
        return f"empty sequence length SQ={SQ}, SK={SK}"
    if tuple(k5.shape[:3]) != (B, N, H) or int(k5.shape[4]) != D:
        return f"incompatible k shape {tuple(k5.shape)} for q {tuple(q5.shape)}"
    if tuple(v5.shape) != (B, N, H, SK, D):
        return f"incompatible v shape {tuple(v5.shape)} for q/k {(B, N, H, SK, D)}"
    if (
        b5.shape[0] not in (1, B)
        or b5.shape[1] != 1
        or b5.shape[2] not in (1, H)
        or b5.shape[3] not in (1, SQ)
        or b5.shape[4] not in (1, SK)
    ):
        return f"incompatible bias shape {tuple(b5.shape)} for {(B, 1, H, SQ, SK)}"
    if mask is not None:
        m5 = _ensure_dims(mask, 5)
        if (
            m5.shape[0] not in (1, B)
            or m5.shape[1] not in (1, N)
            or m5.shape[2] != 1
            or m5.shape[3] != 1
            or m5.shape[4] not in (1, SK)
        ):
            return f"incompatible mask shape {tuple(m5.shape)} for {(B, N, 1, 1, SK)}"
    return None


def flash_triattn_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> bool:
    if torch.is_grad_enabled():
        return False
    if _validate_triattn_operands(q, k, v, bias, mask) is not None:
        return False
    if not supports_triton_cuda(q.device, min_cc=8):
        return False
    dt = q.dtype
    if torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
    if dt not in _SUPPORTED_DTYPES:
        return False
    if q.shape[-1] not in _SUPPORTED_D:
        return False
    q5, k5, v5, b5 = (
        _ensure_dims(q, 5),
        _ensure_dims(k, 5),
        _ensure_dims(v, 5),
        _ensure_dims(bias, 5),
    )
    SQ, SK, D = int(q5.shape[3]), int(k5.shape[3]), int(q5.shape[4])
    SKp = -(-SK // 16) * 16
    if (
        SK * max(int(k5.stride(3)), int(v5.stride(3))) + D >= 2**31
        or SQ * int(q5.stride(3)) + D >= 2**31
        or SQ * abs(int(b5.stride(3))) + SK * abs(int(b5.stride(4))) >= 2**31
        or SQ * SKp >= 2**31
    ):
        return False
    return True


def flash_triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Drop-in Triton flash triangle attention matching ``cuequivariance`` semantics."""
    err = _validate_triattn_operands(q, k, v, bias, mask)
    if err is not None:
        raise ValueError(f"flash_triangle_attention: {err}")
    orig_ndim = q.dim()
    q = _ensure_dims(q, 5)
    k = _ensure_dims(k, 5)
    v = _ensure_dims(v, 5)
    bias = _ensure_dims(bias, 5)
    if mask is not None:
        mask = _ensure_dims(mask, 5)
        if mask.dtype != torch.bool:
            mask = mask.to(torch.bool)

    B, N, H, SQ, D = q.shape
    SK = k.shape[3]
    if torch.is_autocast_enabled("cuda"):
        adt = torch.get_autocast_dtype("cuda")
        if q.dtype != adt:
            q = q.to(adt)
        if k.dtype != adt:
            k = k.to(adt)
        if v.dtype != adt:
            v = v.to(adt)
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    out = torch.empty((B, N, H, SQ, D), dtype=q.dtype, device=q.device)
    if out.numel() == 0:
        while out.dim() > orig_ndim:
            out = out.squeeze(0)
        return out
    if SK == 0:
        out.fill_(float("nan"))
        while out.dim() > orig_ndim:
            out = out.squeeze(0)
        return out

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if bias.dtype != torch.float32:
        bias = bias.float()

    if mask is not None:
        mask_u8 = mask.view(torch.uint8)
        smb = 0 if mask_u8.shape[0] == 1 else mask_u8.stride(0)
        smi = 0 if mask_u8.shape[1] == 1 else mask_u8.stride(1)
        smk = 0 if mask_u8.shape[4] == 1 else mask_u8.stride(4)
        has_mask = True
    else:
        mask_u8 = out
        smb = smi = smk = 0
        has_mask = False

    sbb = 0 if bias.shape[0] == 1 else bias.stride(0)
    sbh = 0 if bias.shape[2] == 1 else bias.stride(2)
    sbq = 0 if bias.shape[3] == 1 else bias.stride(3)
    sbk = 0 if bias.shape[4] == 1 else bias.stride(4)

    cfg = _pick_config(D, q.dtype, q.device, seq_k=SK)
    want16 = q.dtype != torch.float32 and SK >= 256

    SKp = -(-SK // 16) * 16
    if (
        int(SK) * max(int(k.stride(3)), int(v.stride(3))) + D >= 2**31
        or int(SQ) * max(int(q.stride(3)), int(out.stride(3))) + D >= 2**31
        or int(SQ) * abs(int(sbq)) + int(SK) * abs(int(sbk)) >= 2**31
        or SQ * SKp >= 2**31
    ):
        raise ValueError("flash_triangle_attention: tensor too large for int32 tile offsets")
    PB, PK = 32, 128
    nqb = triton.cdiv(SQ, PB)
    n_flags = B * H * nqb
    with torch.cuda.device(q.device):
        bias32 = torch.empty((B, 1, H, SQ, SKp), dtype=torch.float32, device=q.device)
        if want16:
            bias16_t = torch.empty((B, 1, H, SQ, SKp), dtype=q.dtype, device=q.device)
            flags = torch.empty((max(n_flags, 1),), dtype=torch.int32, device=q.device)
        else:
            bias16_t = bias32
            flags = _ONES.get(q.device)
            if flags is None:
                flags = torch.ones((1,), dtype=torch.int32, device=q.device)
                _ONES[q.device] = flags
            n_flags = 1

        _bias_prep[(nqb, B * H)](
            bias,
            bias32,
            bias16_t,
            flags,
            sbb,
            sbh,
            sbq,
            sbk,
            H,
            SQ,
            SK,
            SKp,
            nqb,
            PB=PB,
            PK=PK,
            MAKE16=want16,
            num_warps=4,
            num_stages=2,
        )

        ip = "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"

        def _run_attn(c: Dict[str, int]) -> None:
            bm, bn, rows, order = c["BLOCK_M"], c["BLOCK_N"], c["ROWS"], int(c.get("ORDER", 0))
            n_q, n_r = triton.cdiv(SQ, bm), triton.cdiv(N, rows)
            grid = (n_q, n_r, B * H) if order == 0 else (n_r, n_q, B * H)
            _flash_triattn_fwd[grid](
                q,
                k,
                v,
                bias32,
                bias16_t,
                flags,
                mask_u8,
                out,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                bias32.stride(0),
                bias32.stride(2),
                bias32.stride(3),
                smb,
                smi,
                smk,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                N,
                SQ,
                SK,
                H,
                n_flags,
                float(scale),
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                ROWS=rows,
                HAS_MASK=has_mask,
                BIAS16=1 if want16 else 0,
                ORDER=order,
                MSCAN=1024,
                NFLAG=max(1024, triton.next_power_of_2(n_flags)),
                IP=ip,
                num_warps=c["num_warps"],
                num_stages=c["num_stages"],
            )

        dclass = "fp32" if q.dtype == torch.float32 else "16bit"
        dev_idx = q.device.index if q.device.index is not None else -1
        safe_key = (dev_idx, dclass, D)
        try:
            _run_attn(cfg)
        except Exception as exc:
            if (
                isinstance(exc, (ValueError, TypeError, torch.cuda.OutOfMemoryError))
                or "out of memory" in str(exc).lower()
                or safe_key in _SAFE_KEYS
            ):
                raise
            _SAFE_KEYS.add(safe_key)
            _run_attn(_SAFE_SINGLE_STAGE[dclass][D])
    while out.dim() > orig_ndim:
        out = out.squeeze(0)
    return out
