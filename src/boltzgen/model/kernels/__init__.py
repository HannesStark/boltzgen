"""Pure-Python + Triton inference kernels and hardware-adaptive GPU profiles.

All kernels are optional inference-only accelerations that fall back cleanly to
stock PyTorch on CPU, during training, on unsupported GPUs, or when disabled via
``BOLTZGEN_DISABLE_FAST_KERNELS=1`` (or ``use_kernels=False``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from typing import Optional, Union

import torch

_TRITON_OK: bool | None = None
_HIGH_SMEM_KB_THRESHOLD = 160
_HIGH_SMEM_CCS = ((8, 0), (9, 0), (10, 0), (10, 3))


@dataclass(frozen=True)
class GPUProfile:
    """Hardware-derived inference setup for the active accelerator."""

    device_type: str
    name: str
    cc: tuple[int, int]
    vram_gb: float
    smem_kb: int
    is_rocm: bool
    triton_supported: bool
    low_smem: bool
    bf16_mm_fp32_out: bool
    diffusion_prec: str
    diffusion_use_cuda_graph: bool
    pairformer_max_graphs: int
    esmfold2_trunk_max_tokens: int
    esmfold2_diffusion_max_tokens: int
    esmfold2_persist_trunk: bool
    tier: str


def is_rocm_runtime() -> bool:
    """Return True when running on AMD ROCm (HIP) rather than NVIDIA CUDA."""
    return getattr(torch.version, "hip", None) is not None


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


def cuda_graphs_disabled() -> bool:
    """Return True when the user explicitly disables inference CUDA graphs."""
    val = os.environ.get("BOLTZGEN_DISABLE_CUDA_GRAPHS", "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    val2 = os.environ.get("BOLTZGEN_CUDA_GRAPHS", "").strip().lower()
    if val2 in ("0", "false", "no", "off"):
        return True
    return False


@lru_cache(maxsize=8)
def device_cc(device_index: int) -> tuple[int, int]:
    """Return cached (major, minor) CUDA compute capability."""
    return tuple(torch.cuda.get_device_capability(device_index))


@lru_cache(maxsize=8)
def _device_hw_specs(device_index: int) -> tuple[str, tuple[int, int], int, int, bool]:
    """Query immutable hardware properties for CUDA ``device_index`` once."""
    is_rocm = is_rocm_runtime()
    cc = device_cc(device_index)
    props = torch.cuda.get_device_properties(device_index)
    name = str(getattr(props, "name", f"cuda:{device_index}"))
    total_mem = int(getattr(props, "total_memory", 0))
    smem = max(
        int(getattr(props, "shared_memory_per_block", 0)),
        int(getattr(props, "shared_memory_per_block_optin", 0)),
    )
    return name, cc, total_mem, smem, is_rocm


def supports_triton_cuda(device: torch.device, *, min_cc: int = 8) -> bool:
    """Return True if ``device`` is an NVIDIA CUDA GPU meeting ``min_cc`` with Triton."""
    if fast_kernels_disabled() or not triton_available() or is_rocm_runtime():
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


def _arch_label(cc: tuple[int, int], *, is_rocm: bool) -> str:
    if is_rocm:
        return "rocm"
    major, minor = cc
    if major >= 12:
        return "blackwell-ws"
    if major >= 10:
        return "blackwell"
    if (major, minor) == (9, 0):
        return "hopper"
    if (major, minor) == (8, 9):
        return "ada"
    if (major, minor) == (8, 6):
        return "ampere-ws"
    if major == 8:
        return "ampere"
    if (major, minor) == (7, 5):
        return "turing"
    if major == 7:
        return "volta"
    return "legacy"


def gpu_profile_from_specs(
    name: str,
    cc: tuple[int, int],
    total_memory_bytes: int,
    smem_bytes: int,
    *,
    device_type: str = "cuda",
    is_rocm: bool = False,
    triton_ok: bool = True,
    bf16_mm_fp32: bool = True,
    fast_kernels_off: bool = False,
    cuda_graphs_off: bool = False,
    diffusion_prec_env: str = "",
    pairformer_max_graphs_env: str = "",
) -> GPUProfile:
    """Derive a hardware-tuned :class:`GPUProfile` from raw device capabilities."""
    if device_type != "cuda":
        return GPUProfile(
            device_type=device_type,
            name=name,
            cc=(0, 0),
            vram_gb=0.0,
            smem_kb=0,
            is_rocm=False,
            triton_supported=False,
            low_smem=False,
            bf16_mm_fp32_out=False,
            diffusion_prec="tf32",
            diffusion_use_cuda_graph=False,
            pairformer_max_graphs=0,
            esmfold2_trunk_max_tokens=0,
            esmfold2_diffusion_max_tokens=0,
            esmfold2_persist_trunk=False,
            tier="cpu",
        )

    vram_gb = float(total_memory_bytes) / float(1024**3)
    smem_kb = int(smem_bytes) // 1024
    triton_supported = (
        not is_rocm and cc[0] >= 8 and triton_ok and not fast_kernels_off
    )
    if smem_kb > 0:
        low_smem = smem_kb < _HIGH_SMEM_KB_THRESHOLD
    else:
        low_smem = cc not in _HIGH_SMEM_CCS

    bf16_ok = bool(triton_supported and bf16_mm_fp32)
    env_prec = diffusion_prec_env.strip().lower()
    if env_prec in ("bf16", "tf32", "ieee"):
        if env_prec == "bf16":
            diffusion_prec = "bf16" if bf16_ok else "tf32"
        else:
            diffusion_prec = env_prec
    else:
        diffusion_prec = "bf16" if bf16_ok else "tf32"

    # VRAM tiers (thresholds use GiB so 22.0-22.4 GiB L4/A10G land in std-vram
    # and 31.4 GiB RTX 5090 / RTX PRO 4500 land in mid-vram):
    # - >= 60 GiB: H200, H100, A100-80G, B200, RTX PRO 6000 (96 GiB)
    # - 29-59 GiB: A100-40G, L40S/A40 (48 GiB), RTX 6000 Ada, RTX 5090 / PRO 4500 (32 GiB)
    # - 20-28 GiB: L4 (24 GB), A10G (24 GB), RTX 3090/4090 (24 GB)
    # - < 20 GiB:  T4 (16 GB), RTX 4070/4080 (12-16 GB), RTX 3080
    if vram_gb >= 60.0:
        vram_tier = "high-vram"
        pf_graphs = 2 if (triton_supported and not cuda_graphs_off) else 0
        diff_graph = bool(triton_supported and not cuda_graphs_off)
        esm_trunk = 0 if (is_rocm or cuda_graphs_off) else 256
        esm_diff = 0 if (is_rocm or cuda_graphs_off) else 1024
        esm_persist = not (is_rocm or cuda_graphs_off)
    elif vram_gb >= 29.0:
        vram_tier = "mid-vram"
        pf_graphs = 1 if (triton_supported and not cuda_graphs_off) else 0
        diff_graph = bool(triton_supported and not cuda_graphs_off)
        esm_trunk = 0 if (is_rocm or cuda_graphs_off) else 256
        esm_diff = 0 if (is_rocm or cuda_graphs_off) else 512
        esm_persist = not (is_rocm or cuda_graphs_off)
    elif vram_gb >= 20.0:
        vram_tier = "std-vram"
        pf_graphs = 0
        diff_graph = bool(triton_supported and not cuda_graphs_off)
        esm_trunk = 0 if (is_rocm or cuda_graphs_off) else 256
        esm_diff = 0 if (is_rocm or cuda_graphs_off) else 512
        esm_persist = False
    else:
        vram_tier = "low-vram"
        pf_graphs = 0
        diff_graph = False
        esm_trunk = 0
        esm_diff = 0
        esm_persist = False

    env_pf = pairformer_max_graphs_env.strip()
    if env_pf and triton_supported and not cuda_graphs_off:
        try:
            pf_graphs = max(0, int(env_pf))
        except ValueError:
            pass

    arch = _arch_label(cc, is_rocm=is_rocm)
    return GPUProfile(
        device_type="cuda",
        name=name,
        cc=cc,
        vram_gb=vram_gb,
        smem_kb=smem_kb,
        is_rocm=is_rocm,
        triton_supported=triton_supported,
        low_smem=low_smem,
        bf16_mm_fp32_out=bf16_ok,
        diffusion_prec=diffusion_prec,
        diffusion_use_cuda_graph=diff_graph,
        pairformer_max_graphs=pf_graphs,
        esmfold2_trunk_max_tokens=esm_trunk,
        esmfold2_diffusion_max_tokens=esm_diff,
        esmfold2_persist_trunk=esm_persist,
        tier=f"{arch}-{vram_tier}",
    )


@lru_cache(maxsize=32)
def _cached_cuda_profile(
    idx: int,
    fast_off: bool,
    graphs_off: bool,
    diffusion_prec_env: str,
    pairformer_max_graphs_env: str,
) -> GPUProfile:
    name, cc, total_mem, smem, is_rocm = _device_hw_specs(idx)
    triton_ok = triton_available()
    bf16_ok = (
        supports_bf16_mm_fp32_out(idx)
        if (not is_rocm and cc[0] >= 8 and triton_ok and not fast_off)
        else False
    )
    return gpu_profile_from_specs(
        name=name,
        cc=cc,
        total_memory_bytes=total_mem,
        smem_bytes=smem,
        device_type="cuda",
        is_rocm=is_rocm,
        triton_ok=triton_ok,
        bf16_mm_fp32=bf16_ok,
        fast_kernels_off=fast_off,
        cuda_graphs_off=graphs_off,
        diffusion_prec_env=diffusion_prec_env,
        pairformer_max_graphs_env=pairformer_max_graphs_env,
    )


def detect_gpu_profile(
    device: Optional[Union[torch.device, int, str]] = None,
) -> GPUProfile:
    """Detect the active GPU's capabilities and return a tuned :class:`GPUProfile`.

    Safe to call on CPU-only machines without initializing CUDA.
    """
    dev: Optional[torch.device]
    if device is None:
        if not torch.cuda.is_available():
            return gpu_profile_from_specs("cpu", (0, 0), 0, 0, device_type="cpu")
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        if not torch.cuda.is_available():
            return gpu_profile_from_specs("cpu", (0, 0), 0, 0, device_type="cpu")
        idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return gpu_profile_from_specs(
                dev.type, (0, 0), 0, 0, device_type=dev.type
            )
        idx = dev.index if dev.index is not None else torch.cuda.current_device()

    return _cached_cuda_profile(
        idx,
        fast_kernels_disabled(),
        cuda_graphs_disabled(),
        os.environ.get("BOLTZGEN_DIFFUSION_PREC", ""),
        os.environ.get("BOLTZGEN_PAIRFORMER_MAX_GRAPHS", ""),
    )


def format_gpu_profile(profile: GPUProfile) -> str:
    """Return a concise one-line description of ``profile`` for startup logs."""
    if profile.device_type != "cuda":
        return f"GPU profile: {profile.name} (CPU mode, custom CUDA kernels off)"
    sm = f"sm_{profile.cc[0]}{profile.cc[1]}"
    smem_str = f"{profile.smem_kb} KiB SMEM" if profile.smem_kb > 0 else "SMEM unknown"
    smem_mode = "low" if profile.low_smem else "high"
    return (
        f"GPU profile: {profile.name} ({sm}, {profile.vram_gb:.1f} GiB VRAM, "
        f"{smem_str}, tier={profile.tier}) | "
        f"triton={'on' if profile.triton_supported else 'off'}, "
        f"smem_mode={smem_mode}, "
        f"diffusion_prec={profile.diffusion_prec}, "
        f"diffusion_graph={'on' if profile.diffusion_use_cuda_graph else 'off'}, "
        f"pairformer_graphs={profile.pairformer_max_graphs}"
    )


def clear_gpu_profile_cache() -> None:
    """Clear cached CUDA capability and hardware-profile lookups."""
    device_cc.cache_clear()
    _device_hw_specs.cache_clear()
    supports_bf16_mm_fp32_out.cache_clear()
    _cached_cuda_profile.cache_clear()
