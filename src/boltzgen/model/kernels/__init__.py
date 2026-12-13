"""Pure-Python + Triton inference kernels for BoltzGen models.

All kernels are optional inference-only accelerations that fall back cleanly to
stock PyTorch on CPU, during training, on unsupported GPUs, or when disabled via
``BOLTZGEN_DISABLE_FAST_KERNELS=1`` (or ``use_kernels=False``).
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

_TRITON_OK: bool | None = None


def triton_available() -> bool:
    """Return True if Triton can be imported in this process."""
    global _TRITON_OK
    if _TRITON_OK is None:
        try:
            import triton  # noqa: F401
            import triton.language as tl  # noqa: F401

            _TRITON_OK = True
        except Exception:  # noqa: BLE001
            _TRITON_OK = False
    return _TRITON_OK


def fast_kernels_disabled() -> bool:
    """Return True when the user explicitly disables custom Triton kernels."""
    val = os.environ.get("BOLTZGEN_DISABLE_FAST_KERNELS", "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    val2 = os.environ.get("BOLTZGEN_FAST_KERNELS", "").strip().lower()
    if val2 in ("0", "false", "no", "off"):
        return True
    return False


@lru_cache(maxsize=8)
def device_cc(device_index: int) -> tuple[int, int]:
    """Return cached (major, minor) CUDA compute capability."""
    return tuple(torch.cuda.get_device_capability(device_index))


def supports_triton_cuda(device: torch.device, *, min_cc: int = 8) -> bool:
    """Return True if ``device`` is a CUDA device meeting ``min_cc`` with Triton."""
    if fast_kernels_disabled() or not triton_available():
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return device_cc(idx)[0] >= min_cc


@lru_cache(maxsize=8)
def supports_bf16_mm_fp32_out(device_index: int) -> bool:
    """Probe whether ``torch.mm(..., out_dtype=torch.float32)`` works on CUDA."""
    try:
        dev = torch.device("cuda", device_index)
        a = torch.zeros((8, 8), device=dev, dtype=torch.bfloat16)
        torch.mm(a, a, out_dtype=torch.float32)
        return True
    except Exception:  # noqa: BLE001
        return False
