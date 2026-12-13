# Copyright 2026 Anthropic, PBC.
# SPDX-License-Identifier: Apache-2.0
"""One-pass Triton LayerNorm + Linear + rearrange for AttentionPairBias.proj_z.

Adapted from Anthropic's public Boltz-2 optimization kit
(``boltz2/opt/forward/pairfuse/bz_pairfuse.py``). Reads BF16 or FP32 pair
representations ``z [B, N, N, C]`` once and produces ``[B, H, N, N]`` FP32
attention bias without materializing a full ``z.float()`` copy.

See ``NOTICE.md`` and ``LICENSE.anthropic`` for provenance and licensing.
"""

from __future__ import annotations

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
    def _pb_kernel(
        z_ptr,
        lnw_ptr,
        lnb_ptr,
        w_ptr,
        out_ptr,
        M,
        stride_zr,
        eps,
        C: tl.constexpr,
        H: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < M
        cols = tl.arange(0, C)
        r64 = rows.to(tl.int64)
        x = tl.load(
            z_ptr + r64[:, None] * stride_zr + cols[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        mean = tl.sum(x, axis=1) / C
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / C
        rstd = 1.0 / tl.sqrt(var + eps)
        lnw = tl.load(lnw_ptr + cols).to(tl.float32)
        lnb = tl.load(lnb_ptr + cols).to(tl.float32)
        y = xc * rstd[:, None] * lnw[None, :] + lnb[None, :]
        hh = tl.arange(0, H)
        acc = tl.zeros([BM, H], dtype=tl.float32)
        for h in tl.static_range(H):
            w_h = tl.load(w_ptr + h * C + cols).to(tl.float32)
            col = tl.sum(y * w_h[None, :], axis=1)
            acc = tl.where(hh[None, :] == h, col[:, None], acc)
        optr = out_ptr + hh[None, :].to(tl.int64) * M + r64[:, None]
        tl.store(optr, acc, mask=rmask[:, None])


def fused_proj_z_supported(
    z: torch.Tensor,
    ln: torch.nn.Module,
    lin: torch.nn.Module,
) -> bool:
    if torch.is_grad_enabled():
        return False
    if not (
        torch.is_tensor(z)
        and z.dim() == 4
        and z.dtype in (torch.bfloat16, torch.float32)
        and supports_triton_cuda(z.device, min_cc=8)
    ):
        return False
    if not (
        isinstance(ln, torch.nn.LayerNorm)
        and isinstance(lin, torch.nn.Linear)
        and lin.bias is None
        and ln.weight is not None
        and ln.bias is not None
    ):
        return False
    C = int(lin.weight.shape[1])
    H = int(lin.weight.shape[0])
    return z.shape[-1] == C and C in (64, 128, 256) and H in (4, 8, 16, 32, 64)


def fused_proj_z(
    z: torch.Tensor,
    ln: torch.nn.LayerNorm,
    lin: torch.nn.Linear,
    *,
    bm: int | None = None,
) -> torch.Tensor:
    """Compute ``Rearrange('b i j h -> b h i j')(lin(ln(z)))`` in one Triton pass."""
    B, N, N2, C = z.shape
    H = int(lin.weight.shape[0])
    if bm is None:
        bm = 32 if (C >= 256 and detect_gpu_profile(z.device).low_smem) else 64
    out = torch.empty((B, H, N, N2), dtype=torch.float32, device=z.device)
    M = N * N2
    if B == 0 or M == 0:
        return out
    w32 = (
        lin.weight
        if (lin.weight.dtype == torch.float32 and lin.weight.is_contiguous())
        else lin.weight.float().contiguous()
    )
    lw = (
        ln.weight
        if (ln.weight.dtype == torch.float32 and ln.weight.is_contiguous())
        else ln.weight.float().contiguous()
    )
    lb = (
        ln.bias
        if (ln.bias.dtype == torch.float32 and ln.bias.is_contiguous())
        else ln.bias.float().contiguous()
    )
    eps = float(ln.eps)
    grid = (triton.cdiv(M, bm),)
    with torch.cuda.device(z.device):
        for b in range(B):
            zb = z[b]
            if not (zb.stride(-1) == 1 and zb.stride(1) == C and zb.stride(0) == N2 * C):
                zb = zb.contiguous()
            _pb_kernel[grid](zb, lw, lb, w32, out[b], M, C, eps, C=C, H=H, BM=bm, num_warps=4)
    return out
