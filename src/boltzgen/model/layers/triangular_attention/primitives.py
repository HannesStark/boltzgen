# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import math
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from boltzgen.model.layers.triangular_attention.utils import (
    flatten_final_dims,
    permute_final_dims,
)

import torch.nn as nn
from scipy.stats import truncnorm

from boltzgen.model.layers import initialize as _boltz_init


def _prod(nums):
    out = 1
    for n in nums:
        out = out * n
    return out


def _calculate_fan(linear_weight_shape, fan="fan_in"):
    fan_out, fan_in = linear_weight_shape

    if fan == "fan_in":
        f = fan_in
    elif fan == "fan_out":
        f = fan_out
    elif fan == "fan_avg":
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError("Invalid fan option")

    return f


def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):
    skipped = _boltz_init._active_skip_list()
    if skipped is not None:
        skipped.append((weights, scale, fan))
        return
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    std = math.sqrt(scale) / _boltz_init._TRUNCNORM_STD_2
    size = _prod(shape)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
    samples = np.reshape(samples, shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device))


def lecun_normal_init_(weights):
    trunc_normal_init_(weights, scale=1.0)


def he_normal_init_(weights):
    trunc_normal_init_(weights, scale=2.0)


def glorot_uniform_init_(weights):
    nn.init.xavier_uniform_(weights, gain=1)


def final_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def gating_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def normal_init_(weights):
    torch.nn.init.kaiming_normal_(weights, nonlinearity="linear")


def ipa_point_weights_init_(weights):
    with torch.no_grad():
        softplus_inverse_1 = 0.541324854612918
        weights.fill_(softplus_inverse_1)


class Linear(nn.Linear):
    """
    A Linear layer with built-in nonstandard initializations. Called just
    like torch.nn.Linear.

    Implements the initializers in 1.11.4, plus some additional ones found
    in the code.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        bias: bool = True,
        init: str = "default",
        init_fn: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
        precision=None,
    ):
        """
        Args:
            in_dim:
                The final dimension of inputs to the layer
            out_dim:
                The final dimension of layer outputs
            bias:
                Whether to learn an additive bias. True by default
            init:
                The initializer to use. Choose from:

                "default": LeCun fan-in truncated normal initialization
                "relu": He initialization w/ truncated normal distribution
                "glorot": Fan-average Glorot uniform initialization
                "gating": Weights=0, Bias=1
                "normal": Normal initialization with std=1/sqrt(fan_in)
                "final": Weights=0, Bias=0

                Overridden by init_fn if the latter is not None.
            init_fn:
                A custom initializer taking weight and bias as inputs.
                Overrides init if not None.
        """
        super(Linear, self).__init__(in_dim, out_dim, bias=bias)

        if bias:
            with torch.no_grad():
                self.bias.fill_(0)

        with torch.no_grad():
            if init_fn is not None:
                init_fn(self.weight, self.bias)
            else:
                if init == "default":
                    lecun_normal_init_(self.weight)
                elif init == "relu":
                    he_normal_init_(self.weight)
                elif init == "glorot":
                    glorot_uniform_init_(self.weight)
                elif init == "gating":
                    gating_init_(self.weight)
                    if bias:
                        self.bias.fill_(1.0)
                elif init == "normal":
                    normal_init_(self.weight)
                elif init == "final":
                    final_init_(self.weight)
                else:
                    raise ValueError("Invalid init string.")

        self.precision = precision

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        d = input.dtype

        if self.precision is not None:
            with torch.autocast("cuda", enabled=False):
                bias = (
                    self.bias.to(dtype=self.precision)
                    if self.bias is not None
                    else None
                )
                return nn.functional.linear(
                    input.to(dtype=self.precision),
                    self.weight.to(dtype=self.precision),
                    bias,
                ).to(dtype=d)

        if d is torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                bias = self.bias.to(dtype=d) if self.bias is not None else None
                return nn.functional.linear(input, self.weight.to(dtype=d), bias)

        return nn.functional.linear(input, self.weight, self.bias)


class LayerNorm(nn.Module):
    def __init__(self, c_in, eps=1e-5):
        super(LayerNorm, self).__init__()

        self.c_in = (c_in,)
        self.eps = eps

        self.weight = nn.Parameter(torch.ones(c_in))
        self.bias = nn.Parameter(torch.zeros(c_in))

    def forward(self, x):
        d = x.dtype
        if d is torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                out = nn.functional.layer_norm(
                    x,
                    self.c_in,
                    self.weight.to(dtype=d),
                    self.bias.to(dtype=d),
                    self.eps,
                )
        else:
            out = nn.functional.layer_norm(
                x,
                self.c_in,
                self.weight,
                self.bias,
                self.eps,
            )

        return out


@torch.jit.ignore
def softmax_no_cast(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Softmax, but without automatic casting to fp32 when the input is of
    type bfloat16
    """
    d = t.dtype
    if d is torch.bfloat16:
        with torch.autocast("cuda", enabled=False):
            s = torch.nn.functional.softmax(t, dim=dim)
    else:
        s = torch.nn.functional.softmax(t, dim=dim)

    return s


# @torch.jit.script
def _attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: List[torch.Tensor],
) -> torch.Tensor:
    # [*, H, C_hidden, K]
    key = permute_final_dims(key, (1, 0))

    # [*, H, Q, K]
    a = torch.matmul(query, key)

    for b in biases:
        a += b

    a = softmax_no_cast(a, -1)

    # [*, H, Q, C_hidden]
    a = torch.matmul(a, value)

    return a


logger = logging.getLogger(__name__)
_FLASH_TRIATTN_DISABLED = False
_CUEQ_SM120_TRIATTN_DISABLED = False
_CUEQ_SM120_MIN_SEQ_K = 200
_CUEQ_SM120_MIN_SEQ_Q = 101
_CUEQ_SM120F_SUPPORT: Optional[bool] = None


def _cueq_has_sm120f_support() -> bool:
    """Return True if installed cuequivariance_ops_torch supports SM120f."""
    global _CUEQ_SM120F_SUPPORT
    if _CUEQ_SM120F_SUPPORT is None:
        try:
            import importlib

            cueq_mod = importlib.import_module(
                "cuequivariance_ops_torch.triangle_attention"
            )
            _CUEQ_SM120F_SUPPORT = bool(
                getattr(cueq_mod, "_HAS_SM120F_SUPPORT", False)
            )
        except Exception:  # noqa: BLE001
            _CUEQ_SM120F_SUPPORT = False
    return _CUEQ_SM120F_SUPPORT


def _prefer_cueq_sm120_triattn(
    q: torch.Tensor, k: torch.Tensor, *, is_training: bool = False
) -> Optional[torch.dtype]:
    """Return target 16-bit dtype when cuEq SM120f beats Triton on Blackwell sm_120."""
    if (
        is_training
        or _CUEQ_SM120_TRIATTN_DISABLED
        or torch.is_grad_enabled()
        or not q.is_cuda
    ):
        return None
    from boltzgen.model.kernels import detect_gpu_profile, fast_kernels_disabled

    if fast_kernels_disabled():
        return None
    profile = detect_gpu_profile(q.device)
    if profile.is_rocm or profile.cc != (12, 0):
        return None
    eff_dt = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else q.dtype
    )
    if eff_dt not in (torch.bfloat16, torch.float16):
        return None
    if (
        q.dim() < 4
        or k.dim() != q.dim()
        or q.shape[-1] not in (32, 64, 128)
        or q.shape[-2] < _CUEQ_SM120_MIN_SEQ_Q
        or k.shape[-2] < _CUEQ_SM120_MIN_SEQ_K
        or (k.shape[-2] % 8) != 0
    ):
        return None
    if not _cueq_has_sm120f_support():
        return None
    return eff_dt


def _fallback_pytorch_triattn(q, k, v, tri_bias, mask, scale):
    if mask is not None and torch.float16 in (q.dtype, k.dtype, tri_bias.dtype):
        # Compute masked FP32 logits so -1e9 never overflows FP16 to -inf -> NaN,
        # and apply the mask after tri_bias so large bias values cannot override masked keys.
        a = torch.matmul((q * scale).float(), permute_final_dims(k.float(), (1, 0)))
        a = a + tri_bias.float()
        a = a.masked_fill(~mask.bool(), -1e9)
        a = torch.softmax(a, dim=-1).to(v.dtype)
        return torch.matmul(a, v)
    biases = [tri_bias]
    if mask is not None:
        zero = torch.zeros((), dtype=tri_bias.dtype, device=q.device)
        neg_inf = torch.full((), -1e9, dtype=tri_bias.dtype, device=q.device)
        biases = [torch.where(mask, zero, neg_inf), tri_bias]
    return _attention(q * scale, k, v, biases)


@torch.compiler.disable
def kernel_triangular_attn(q, k, v, tri_bias, mask, scale, *, is_training: bool = False):
    global _FLASH_TRIATTN_DISABLED, _CUEQ_SM120_TRIATTN_DISABLED
    sm120_dt = _prefer_cueq_sm120_triattn(q, k, is_training=is_training)
    if sm120_dt is not None:
        try:
            from cuequivariance_torch.primitives.triangle import triangle_attention

            q_c = q if q.dtype == sm120_dt else q.to(sm120_dt)
            k_c = k if k.dtype == sm120_dt else k.to(sm120_dt)
            v_c = v if v.dtype == sm120_dt else v.to(sm120_dt)
            b_c = tri_bias if tri_bias.dtype == sm120_dt else tri_bias.to(sm120_dt)
            return triangle_attention(q_c, k_c, v_c, b_c, mask=mask, scale=scale)
        except Exception as exc:  # noqa: BLE001
            if (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or "out of memory" in str(exc).lower()
            ):
                raise
            if not isinstance(exc, (ValueError, NotImplementedError)):
                _CUEQ_SM120_TRIATTN_DISABLED = True
                logger.warning(
                    "cuEquivariance SM120f triangle attention unavailable; falling back to Triton: %s",
                    exc,
                )
    if not is_training and not _FLASH_TRIATTN_DISABLED:
        from boltzgen.model.kernels.triattn import (
            flash_triangle_attention,
            flash_triattn_supported,
        )

        if flash_triattn_supported(q, k, v, tri_bias, mask=mask):
            try:
                return flash_triangle_attention(
                    q, k, v, tri_bias, mask=mask, scale=scale
                )
            except Exception as exc:  # noqa: BLE001
                if (
                    isinstance(
                        exc, (ValueError, TypeError, torch.cuda.OutOfMemoryError)
                    )
                    or "out of memory" in str(exc).lower()
                ):
                    raise
                _FLASH_TRIATTN_DISABLED = True
                logger.warning(
                    "Triton flash triangle attention unavailable; falling back: %s",
                    exc,
                )
    try:
        from cuequivariance_torch.primitives.triangle import triangle_attention

        return triangle_attention(q, k, v, tri_bias, mask=mask, scale=scale)
    except (ImportError, NotImplementedError):
        return _fallback_pytorch_triattn(q, k, v, tri_bias, mask, scale)


class Attention(nn.Module):
    """
    Standard multi-head attention using AlphaFold's default layer
    initialization. Allows multiple bias vectors.
    """

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_hidden: int,
        no_heads: int,
        gating: bool = True,
    ):
        """
        Args:
            c_q:
                Input dimension of query data
            c_k:
                Input dimension of key data
            c_v:
                Input dimension of value data
            c_hidden:
                Per-head hidden dimension
            no_heads:
                Number of attention heads
            gating:
                Whether the output should be gated using query data
        """
        super(Attention, self).__init__()

        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.gating = gating

        # DISCREPANCY: c_hidden is not the per-head channel dimension, as
        # stated in the supplement, but the overall channel dimension.

        self.linear_q = Linear(
            self.c_q, self.c_hidden * self.no_heads, bias=False, init="glorot"
        )
        self.linear_k = Linear(
            self.c_k, self.c_hidden * self.no_heads, bias=False, init="glorot"
        )
        self.linear_v = Linear(
            self.c_v, self.c_hidden * self.no_heads, bias=False, init="glorot"
        )
        self.linear_o = Linear(
            self.c_hidden * self.no_heads, self.c_q, bias=False, init="final"
        )

        self.linear_g = None
        if self.gating:
            self.linear_g = Linear(
                self.c_q, self.c_hidden * self.no_heads, bias=False, init="gating"
            )

        self.sigmoid = nn.Sigmoid()

    def _prep_qkv(
        self, q_x: torch.Tensor, kv_x: torch.Tensor, apply_scale: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # [*, Q/K/V, H * C_hidden]
        q = self.linear_q(q_x)
        k = self.linear_k(kv_x)
        v = self.linear_v(kv_x)

        # [*, Q/K, H, C_hidden]
        q = q.view(q.shape[:-1] + (self.no_heads, -1))
        k = k.view(k.shape[:-1] + (self.no_heads, -1))
        v = v.view(v.shape[:-1] + (self.no_heads, -1))

        # [*, H, Q/K, C_hidden]
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)

        if apply_scale:
            q /= math.sqrt(self.c_hidden)

        return q, k, v

    def _wrap_up(self, o: torch.Tensor, q_x: torch.Tensor) -> torch.Tensor:
        if self.linear_g is not None:
            g = self.sigmoid(self.linear_g(q_x))

            # [*, Q, H, C_hidden]
            g = g.view(g.shape[:-1] + (self.no_heads, -1))
            o = o * g

        # [*, Q, H * C_hidden]
        o = flatten_final_dims(o, 2)

        # [*, Q, C_q]
        o = self.linear_o(o)

        return o

    def forward(
        self,
        q_x: torch.Tensor,
        kv_x: torch.Tensor,
        tri_bias: torch.Tensor,
        mask_bias: torch.Tensor,
        mask: torch.Tensor,
        use_kernels: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            q_x:
                [*, Q, C_q] query data
            kv_x:
                [*, K, C_k] key data
            biases:
                List of biases that broadcast to [*, H, Q, K]
            use_kernels:
                Whether to use the cuEquivariance triangle kernel.

        Returns
            [*, Q, C_q] attention update
        """
        q, k, v = self._prep_qkv(q_x, kv_x, apply_scale=not use_kernels)

        if use_kernels:
            scale = 1.0 / math.sqrt(self.c_hidden)
            o = kernel_triangular_attn(
                q,
                k,
                v,
                tri_bias=tri_bias,
                mask=mask.bool(),
                scale=scale,
                is_training=self.training,
            )
            o = o.transpose(-2, -3)

        else:
            biases = [mask_bias, tri_bias]
            o = _attention(q, k, v, biases)
            o = o.transpose(-2, -3)

        o = self._wrap_up(o, q_x)

        return o
