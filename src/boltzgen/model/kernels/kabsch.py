# Copyright 2026 Anthropic, PBC.
# SPDX-License-Identifier: Apache-2.0
"""Sync-free, CUDA-graph-capturable 3x3 Kabsch SVD in FP64 registers (Triton).

Adapted from Anthropic's public Boltz-2 optimization kit
(``boltz2/opt/forward/sampler/src/bz_sampler.py``). See ``NOTICE.md``.
"""

from __future__ import annotations

import torch

from boltzgen.model.kernels import supports_triton_cuda, triton_available

if triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _jacobi_rot(app, aqq, apq):
        """Jacobi rotation (c, s) annihilating apq of symmetric 2x2 [[app, apq], [apq, aqq]]."""
        small = tl.abs(apq) < 1e-300
        theta = (aqq - app) / (2.0 * tl.where(small, 1.0, apq))
        t = tl.where(theta >= 0, 1.0, -1.0) / (
            tl.abs(theta) + tl.sqrt(theta * theta + 1.0)
        )
        c = 1.0 / tl.sqrt(t * t + 1.0)
        s = t * c
        c = tl.where(small, 1.0, c)
        s = tl.where(small, 0.0, s)
        return c, s

    @triton.jit
    def _kabsch3_kernel(Hp, Rp, DETp, SMINp, NSWEEP: tl.constexpr):
        """Per batch element b: H = Hp[b] (3x3 fp32, row-major) = U S Vh;
        R = U diag(1, 1, det(U Vh)) Vh -> Rp[b], det(U Vh) -> DETp[b],
        smallest singular value -> SMINp[b]. Computed in FP64 registers."""
        b = tl.program_id(0).to(tl.int64)
        base = Hp + b * 9
        h00 = tl.load(base + 0).to(tl.float64)
        h01 = tl.load(base + 1).to(tl.float64)
        h02 = tl.load(base + 2).to(tl.float64)
        h10 = tl.load(base + 3).to(tl.float64)
        h11 = tl.load(base + 4).to(tl.float64)
        h12 = tl.load(base + 5).to(tl.float64)
        h20 = tl.load(base + 6).to(tl.float64)
        h21 = tl.load(base + 7).to(tl.float64)
        h22 = tl.load(base + 8).to(tl.float64)

        a00 = h00 * h00 + h10 * h10 + h20 * h20
        a01 = h00 * h01 + h10 * h11 + h20 * h21
        a02 = h00 * h02 + h10 * h12 + h20 * h22
        a11 = h01 * h01 + h11 * h11 + h21 * h21
        a12 = h01 * h02 + h11 * h12 + h21 * h22
        a22 = h02 * h02 + h12 * h12 + h22 * h22

        v00 = a00 * 0.0 + 1.0
        v01 = a00 * 0.0
        v02 = a00 * 0.0
        v10 = a00 * 0.0
        v11 = a00 * 0.0 + 1.0
        v12 = a00 * 0.0
        v20 = a00 * 0.0
        v21 = a00 * 0.0
        v22 = a00 * 0.0 + 1.0

        for _ in tl.static_range(NSWEEP):
            c, s = _jacobi_rot(a00, a11, a01)
            n00 = c * c * a00 - 2.0 * s * c * a01 + s * s * a11
            n11 = s * s * a00 + 2.0 * s * c * a01 + c * c * a11
            n02 = c * a02 - s * a12
            n12 = s * a02 + c * a12
            a00 = n00
            a11 = n11
            a01 = a00 * 0.0
            a02 = n02
            a12 = n12
            t0 = c * v00 - s * v01
            t1 = s * v00 + c * v01
            v00 = t0
            v01 = t1
            t0 = c * v10 - s * v11
            t1 = s * v10 + c * v11
            v10 = t0
            v11 = t1
            t0 = c * v20 - s * v21
            t1 = s * v20 + c * v21
            v20 = t0
            v21 = t1

            c, s = _jacobi_rot(a00, a22, a02)
            n00 = c * c * a00 - 2.0 * s * c * a02 + s * s * a22
            n22 = s * s * a00 + 2.0 * s * c * a02 + c * c * a22
            n01 = c * a01 - s * a12
            n21 = s * a01 + c * a12
            a00 = n00
            a22 = n22
            a02 = a00 * 0.0
            a01 = n01
            a12 = n21
            t0 = c * v00 - s * v02
            t1 = s * v00 + c * v02
            v00 = t0
            v02 = t1
            t0 = c * v10 - s * v12
            t1 = s * v10 + c * v12
            v10 = t0
            v12 = t1
            t0 = c * v20 - s * v22
            t1 = s * v20 + c * v22
            v20 = t0
            v22 = t1

            c, s = _jacobi_rot(a11, a22, a12)
            n11 = c * c * a11 - 2.0 * s * c * a12 + s * s * a22
            n22 = s * s * a11 + 2.0 * s * c * a12 + c * c * a22
            n01 = c * a01 - s * a02
            n02 = s * a01 + c * a02
            a11 = n11
            a22 = n22
            a12 = a11 * 0.0
            a01 = n01
            a02 = n02
            t0 = c * v01 - s * v02
            t1 = s * v01 + c * v02
            v01 = t0
            v02 = t1
            t0 = c * v11 - s * v12
            t1 = s * v11 + c * v12
            v11 = t0
            v12 = t1
            t0 = c * v21 - s * v22
            t1 = s * v21 + c * v22
            v21 = t0
            v22 = t1

        l0 = a00
        l1 = a11
        l2 = a22
        sw = l1 > l0
        l0, l1 = tl.where(sw, l1, l0), tl.where(sw, l0, l1)
        x0, x1 = tl.where(sw, v01, v00), tl.where(sw, v00, v01)
        v00 = x0
        v01 = x1
        x0, x1 = tl.where(sw, v11, v10), tl.where(sw, v10, v11)
        v10 = x0
        v11 = x1
        x0, x1 = tl.where(sw, v21, v20), tl.where(sw, v20, v21)
        v20 = x0
        v21 = x1

        sw = l2 > l1
        l1, l2 = tl.where(sw, l2, l1), tl.where(sw, l1, l2)
        x0, x1 = tl.where(sw, v02, v01), tl.where(sw, v01, v02)
        v01 = x0
        v02 = x1
        x0, x1 = tl.where(sw, v12, v11), tl.where(sw, v11, v12)
        v11 = x0
        v12 = x1
        x0, x1 = tl.where(sw, v22, v21), tl.where(sw, v21, v22)
        v21 = x0
        v22 = x1

        sw = l1 > l0
        l0, l1 = tl.where(sw, l1, l0), tl.where(sw, l0, l1)
        x0, x1 = tl.where(sw, v01, v00), tl.where(sw, v00, v01)
        v00 = x0
        v01 = x1
        x0, x1 = tl.where(sw, v11, v10), tl.where(sw, v10, v11)
        v10 = x0
        v11 = x1
        x0, x1 = tl.where(sw, v21, v20), tl.where(sw, v20, v21)
        v20 = x0
        v21 = x1

        u00 = h00 * v00 + h01 * v10 + h02 * v20
        u10 = h10 * v00 + h11 * v10 + h12 * v20
        u20 = h20 * v00 + h21 * v10 + h22 * v20
        nrm0 = tl.sqrt(u00 * u00 + u10 * u10 + u20 * u20)
        ok0 = nrm0 > 1e-200
        safe0 = tl.where(ok0, nrm0, 1.0)
        u00 = tl.where(ok0, u00 / safe0, 1.0)
        u10 = tl.where(ok0, u10 / safe0, 0.0)
        u20 = tl.where(ok0, u20 / safe0, 0.0)

        u01 = h00 * v01 + h01 * v11 + h02 * v21
        u11 = h10 * v01 + h11 * v11 + h12 * v21
        u21 = h20 * v01 + h21 * v11 + h22 * v21
        dt = u00 * u01 + u10 * u11 + u20 * u21
        u01 = u01 - dt * u00
        u11 = u11 - dt * u10
        u21 = u21 - dt * u20
        nrm = tl.sqrt(u01 * u01 + u11 * u11 + u21 * u21)
        ok1 = nrm > tl.maximum(1e-12 * nrm0, 1e-30)
        use_xy = (u00 * u00 + u10 * u10) >= 0.5
        f01 = tl.where(use_xy, -u10, 0.0)
        f11 = tl.where(use_xy, u00, -u20)
        f21 = tl.where(use_xy, 0.0, u10)
        fn = tl.sqrt(f01 * f01 + f11 * f11 + f21 * f21)
        safef = tl.where(fn > 1e-30, fn, 1.0)
        f01 = f01 / safef
        f11 = f11 / safef
        f21 = f21 / safef
        safe1 = tl.where(ok1, nrm, 1.0)
        u01 = tl.where(ok1, u01 / safe1, f01)
        u11 = tl.where(ok1, u11 / safe1, f11)
        u21 = tl.where(ok1, u21 / safe1, f21)

        c02 = u10 * u21 - u20 * u11
        c12 = u20 * u01 - u00 * u21
        c22 = u00 * u11 - u10 * u01
        w02 = h00 * v02 + h01 * v12 + h02 * v22
        w12 = h10 * v02 + h11 * v12 + h12 * v22
        w22 = h20 * v02 + h21 * v12 + h22 * v22
        sg = tl.where(c02 * w02 + c12 * w12 + c22 * w22 < 0, -1.0, 1.0)
        u02 = sg * c02
        u12 = sg * c12
        u22 = sg * c22

        detU = (
            u00 * (u11 * u22 - u12 * u21)
            - u01 * (u10 * u22 - u12 * u20)
            + u02 * (u10 * u21 - u11 * u20)
        )
        detV = (
            v00 * (v11 * v22 - v12 * v21)
            - v01 * (v10 * v22 - v12 * v20)
            + v02 * (v10 * v21 - v11 * v20)
        )
        det = detU * detV
        u02 = u02 * det
        u12 = u12 * det
        u22 = u22 * det

        r00 = u00 * v00 + u01 * v01 + u02 * v02
        r01 = u00 * v10 + u01 * v11 + u02 * v12
        r02 = u00 * v20 + u01 * v21 + u02 * v22
        r10 = u10 * v00 + u11 * v01 + u12 * v02
        r11 = u10 * v10 + u11 * v11 + u12 * v12
        r12 = u10 * v20 + u11 * v21 + u12 * v22
        r20 = u20 * v00 + u21 * v01 + u22 * v02
        r21 = u20 * v10 + u21 * v11 + u22 * v12
        r22 = u20 * v20 + u21 * v21 + u22 * v22

        ob = Rp + b * 9
        tl.store(ob + 0, r00.to(tl.float32))
        tl.store(ob + 1, r01.to(tl.float32))
        tl.store(ob + 2, r02.to(tl.float32))
        tl.store(ob + 3, r10.to(tl.float32))
        tl.store(ob + 4, r11.to(tl.float32))
        tl.store(ob + 5, r12.to(tl.float32))
        tl.store(ob + 6, r20.to(tl.float32))
        tl.store(ob + 7, r21.to(tl.float32))
        tl.store(ob + 8, r22.to(tl.float32))
        tl.store(DETp + b, det.to(tl.float32))
        tl.store(SMINp + b, tl.sqrt(tl.maximum(l2, 0.0)).to(tl.float32))


def kabsch_supported(device: torch.device) -> bool:
    return supports_triton_cuda(device, min_cc=8)


def kabsch_rotation_device(
    cov32: torch.Tensor,
    r_out: torch.Tensor,
    det_out: torch.Tensor,
    smin_out: torch.Tensor,
) -> None:
    """Compute proper Kabsch rotation ``R = U diag(1, 1, det(U Vh)) Vh`` in-place.

    ``cov32`` must be contiguous ``[B, 3, 3]`` float32 on CUDA.
    """
    cov32 = cov32.contiguous()
    with torch.cuda.device(cov32.device):
        _kabsch3_kernel[(int(cov32.shape[0]),)](
            cov32, r_out, det_out, smin_out, NSWEEP=8, num_warps=1
        )


def weighted_rigid_align_fast(
    true_coords: torch.Tensor,
    pred_coords: torch.Tensor,
    weights_3d: torch.Tensor,
    inv_weight_sum: torch.Tensor,
    r_buf: torch.Tensor,
    det_buf: torch.Tensor,
    smin_buf: torch.Tensor,
) -> torch.Tensor:
    """Sync-free, graph-capturable weighted rigid alignment of ``true_coords`` to ``pred_coords``.

    ``weights_3d`` is precomputed ``(mask * weights).unsqueeze(-1)`` ``[B, M, 1]`` fp32;
    ``inv_weight_sum`` is precomputed ``1.0 / weights_3d.sum(dim=1, keepdim=True)`` ``[B, 1, 1]``.
    """
    true_f = true_coords.float()
    pred_f = pred_coords.float()
    true_centroid = (true_f * weights_3d).sum(dim=1, keepdim=True) * inv_weight_sum
    pred_centroid = (pred_f * weights_3d).sum(dim=1, keepdim=True) * inv_weight_sum
    true_c = true_f - true_centroid
    pred_c = pred_f - pred_centroid
    # cov[b, i, j] = sum_n (w[b, n] * pred_c[b, n, i]) * true_c[b, n, j]
    cov = torch.bmm((weights_3d * pred_c).transpose(1, 2), true_c).contiguous()
    kabsch_rotation_device(cov, r_buf, det_buf, smin_buf)
    # aligned[b, n, j] = sum_i true_c[b, n, i] * R[b, j, i] + pred_centroid[b, 0, j]
    aligned = torch.bmm(true_c, r_buf.transpose(1, 2)) + pred_centroid
    return aligned.to(dtype=true_coords.dtype).detach()
