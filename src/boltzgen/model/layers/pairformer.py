from typing import Tuple

import torch
from torch import Tensor, nn
from functools import partial

from boltzgen.data import const
from boltzgen.model.layers.attention import AttentionPairBias
from boltzgen.model.layers.dropout import get_dropout_mask
from boltzgen.model.layers.transition import Transition
from boltzgen.model.layers.triangular import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)

# Triangle attention wrappers (cuEq inside)
from boltzgen.model.layers.triangular_attention.attention import (
    TriangleAttentionEndingNode,
    TriangleAttentionStartingNode,
)


def _invalidate_pairformer_graph_hook(module, _incompatible) -> None:
    module.invalidate_graph_cache()


class PairformerModule(nn.Module):
    """Pairformer module."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_blocks: int,
        num_heads: int = 16,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.num_heads = num_heads
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers = nn.ModuleList()
        for i in range(num_blocks):
            self.layers.append(
                PairformerLayer(
                    token_s,
                    token_z,
                    num_heads,
                    dropout,
                    pairwise_head_width,
                    pairwise_num_heads,
                    post_layer_norm,
                ),
            )
        self._graph_cache = {}
        self._graph_order = []
        self._shape_hits = {}
        self._capture_stream = None
        self._graph_disabled = False
        self.register_load_state_dict_post_hook(_invalidate_pairformer_graph_hook)

    def invalidate_graph_cache(self) -> None:
        self._graph_cache.clear()
        self._graph_order.clear()
        self._shape_hits.clear()

    def train(self, mode: bool = True):
        if mode:
            self.invalidate_graph_cache()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self.invalidate_graph_cache()
        return super()._apply(fn, recurse=recurse)

    def _run_layers(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: int | None,
        use_kernels: bool,
    ) -> Tuple[Tensor, Tensor]:
        for layer in self.layers:
            if self.activation_checkpointing:
                s, z = torch.utils.checkpoint.checkpoint(
                    layer,
                    s,
                    z,
                    mask,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels=use_kernels,
                    use_reentrant=False,
                )
            else:
                s, z = layer(
                    s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels=use_kernels
                )
        return s, z

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        *,
        use_kernels: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        if not self.training:
            if z.shape[1] > const.chunk_size_threshold:
                chunk_size_tri_attn = 128
            else:
                chunk_size_tri_attn = 512
        else:
            chunk_size_tri_attn = None

        # Capture launch-bound Pairformer stacks (N <= 512) in a bounded-LRU CUDA graph.
        can_graph = (
            not self.training
            and not torch.is_grad_enabled()
            and use_kernels
            and not self.activation_checkpointing
            and not self._graph_disabled
            and s.is_cuda
            and z.is_cuda
            and z.shape[0] == 1
            and 1 <= z.shape[1] <= 512
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        )
        max_graphs = 0
        if can_graph:
            from boltzgen.model.kernels import detect_gpu_profile

            profile = detect_gpu_profile(s.device)
            max_graphs = profile.pairformer_max_graphs
            can_graph = profile.triton_supported and max_graphs > 0

        if can_graph:
            ac_on = torch.is_autocast_enabled("cuda")
            ac_dt = torch.get_autocast_dtype("cuda") if ac_on else None
            key = (
                tuple(s.shape),
                s.dtype,
                tuple(z.shape),
                z.dtype,
                tuple(mask.shape),
                mask.dtype,
                tuple(pair_mask.shape),
                pair_mask.dtype,
                ac_on,
                ac_dt,
                s.device,
            )
            entry = self._graph_cache.get(key)
            if entry is None:
                hits = self._shape_hits.get(key, 0) + 1
                self._shape_hits[key] = hits
                # Only pay graph capture overhead once a shape repeats across
                # multiple designs (> 4 calls with default recycling_steps=3).
                if hits < 5:
                    return self._run_layers_oom_safe(
                        s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels
                    )
                # Evict oldest graphs according to detected GPU VRAM tier.
                while len(self._graph_order) >= max_graphs:
                    old_key = self._graph_order.pop(0)
                    self._graph_cache.pop(old_key, None)
                stream = self._capture_stream
                if stream is None or stream.device != s.device:
                    stream = torch.cuda.Stream(device=s.device)
                    self._capture_stream = stream
                capture_oom = False
                capture_failed = False
                s_in = z_in = m_in = pm_in = g = s_out = z_out = None
                try:
                    s_in = s.contiguous().clone()
                    z_in = z.contiguous().clone()
                    m_in = mask.contiguous().clone()
                    pm_in = pair_mask.contiguous().clone()
                    stream.wait_stream(torch.cuda.current_stream(s.device))
                    with torch.cuda.stream(stream), torch.autocast(
                        "cuda",
                        enabled=ac_on,
                        dtype=ac_dt if ac_dt is not None else torch.bfloat16,
                        cache_enabled=False,
                    ):
                        # Warm up kernels/cuBLAS on capture stream before capture.
                        self._run_layers(
                            s_in, z_in, m_in, pm_in, chunk_size_tri_attn, use_kernels
                        )
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=stream):
                            s_out, z_out = self._run_layers(
                                s_in,
                                z_in,
                                m_in,
                                pm_in,
                                chunk_size_tri_attn,
                                use_kernels,
                            )
                    entry = (g, s_in, z_in, m_in, pm_in, s_out, z_out)
                    self._graph_cache[key] = entry
                    self._graph_order.append(key)
                except torch.cuda.OutOfMemoryError:
                    capture_oom = True
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        capture_oom = True
                    else:
                        capture_failed = True
                finally:
                    torch.cuda.current_stream(s.device).wait_stream(stream)
                    if capture_oom or capture_failed:
                        del s_in, z_in, m_in, pm_in, g, s_out, z_out
                if capture_oom:
                    self.invalidate_graph_cache()
                    self._graph_disabled = True
                    torch.cuda.empty_cache()
                    return self._run_layers(
                        s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels
                    )
                if capture_failed:
                    self.invalidate_graph_cache()
                    self._graph_disabled = True
                    torch.cuda.empty_cache()
                    return self._run_layers(
                        s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels
                    )
            else:
                if key in self._graph_order:
                    self._graph_order.remove(key)
                self._graph_order.append(key)
            g, s_in, z_in, m_in, pm_in, s_out, z_out = entry
            s_in.copy_(s)
            z_in.copy_(z)
            m_in.copy_(mask)
            pm_in.copy_(pair_mask)
            g.replay()
            return s_out.clone(), z_out.clone()

        return self._run_layers_oom_safe(
            s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels
        )

    def _run_layers_oom_safe(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: int,
        use_kernels: bool,
    ) -> Tuple[Tensor, Tensor]:
        try:
            return self._run_layers(
                s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if (
                not isinstance(exc, torch.cuda.OutOfMemoryError)
                and "out of memory" not in str(exc).lower()
            ):
                raise
            if not self._graph_cache:
                raise
            self.invalidate_graph_cache()
            torch.cuda.empty_cache()
        return self._run_layers(
            s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels
        )


class PairformerLayer(nn.Module):
    """Pairformer module."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_heads: int = 16,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.dropout = dropout
        self.num_heads = num_heads
        self.post_layer_norm = post_layer_norm

        self.pre_norm_s = nn.LayerNorm(token_s)
        self.attention = AttentionPairBias(token_s, token_z, num_heads)

        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)

        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )

        self.transition_s = Transition(token_s, token_s * 4)
        self.transition_z = Transition(token_z, token_z * 4)

        self.s_post_norm = (
            nn.LayerNorm(token_s) if self.post_layer_norm else nn.Identity()
        )

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: int = None,
        *,
        use_kernels: bool = False,
        use_cuequiv_mul: bool = False,
        use_cuequiv_attn: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        # Compute pairwise stack
        if self.training:
            dropout = get_dropout_mask(self.dropout, z, self.training)
            z = z + dropout * self.tri_mul_out(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )

            dropout = get_dropout_mask(self.dropout, z, self.training)
            z = z + dropout * self.tri_mul_in(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )

            dropout = get_dropout_mask(self.dropout, z, self.training)
            z = z + dropout * self.tri_att_start(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )

            dropout = get_dropout_mask(self.dropout, z, self.training, columnwise=True)
            z = z + dropout * self.tri_att_end(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )
        else:
            # Preserve FP32 residual promotion for 16-bit updates (matching baseline eval dropout)
            # without downgrading FP64 updates.
            tri_out = self.tri_mul_out(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )
            z = z + (
                tri_out.float()
                if tri_out.dtype in (torch.float16, torch.bfloat16)
                else tri_out
            )
            z = z + self.tri_mul_in(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )
            z = z + self.tri_att_start(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )
            z = z + self.tri_att_end(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )

        z = z + self.transition_z(z)

        # Compute sequence stack
        with torch.autocast("cuda", enabled=False):
            s_normed = self.pre_norm_s(s.float())
            s = s.float() + self.attention(
                s=s_normed,
                z=z,
                mask=mask.float(),
                k_in=s_normed,
                use_kernels=use_kernels,
            )
            s = s + self.transition_s(s)
            s = self.s_post_norm(s)

        return s, z


class PairformerNoSeqModule(nn.Module):
    """Pairformer module without sequence track."""

    def __init__(
        self,
        token_z: int,
        num_blocks: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers = nn.ModuleList()
        for i in range(num_blocks):
            self.layers.append(
                PairformerNoSeqLayer(
                    token_z,
                    dropout,
                    pairwise_head_width,
                    pairwise_num_heads,
                    post_layer_norm,
                ),
            )

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor,
        *,
        use_kernels: bool = False,
    ) -> Tensor:
        if not self.training:
            if z.shape[1] > const.chunk_size_threshold:
                chunk_size_tri_attn = 128
            else:
                chunk_size_tri_attn = 512
        else:
            chunk_size_tri_attn = None

        for layer in self.layers:
            if self.activation_checkpointing:
                # torch.utils.checkpoint does not accept keyword arguments, wrap the
                # call in a lambda that closes over use_kernels.
                z = torch.utils.checkpoint.checkpoint(
                    partial(layer, use_kernels=use_kernels),
                    z,
                    pair_mask,
                    chunk_size_tri_attn,
                )
            else:
                z = layer(
                    z,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels=use_kernels,
                )
        return z


class PairformerNoSeqLayer(nn.Module):
    """Pairformer module without sequence track."""

    def __init__(
        self,
        token_z: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm
        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)

        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )

        self.transition_z = Transition(token_z, token_z * 4)

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: int = None,
        *,
        use_kernels: bool = False,
        use_cuequiv_mul: bool = False,
        use_cuequiv_attn: bool = False,
    ) -> Tensor:
        # Compute pairwise stack
        if self.training:
            dropout = get_dropout_mask(self.dropout, z, self.training)
            z = z + dropout * self.tri_mul_out(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )

            dropout = get_dropout_mask(self.dropout, z, self.training)
            z = z + dropout * self.tri_mul_in(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )

            dropout = get_dropout_mask(self.dropout, z, self.training)
            z = z + dropout * self.tri_att_start(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )

            dropout = get_dropout_mask(self.dropout, z, self.training, columnwise=True)
            z = z + dropout * self.tri_att_end(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )
        else:
            # Preserve FP32 residual promotion for 16-bit updates (matching baseline eval dropout)
            # without downgrading FP64 updates.
            tri_out = self.tri_mul_out(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )
            z = z + (
                tri_out.float()
                if tri_out.dtype in (torch.float16, torch.bfloat16)
                else tri_out
            )
            z = z + self.tri_mul_in(
                z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
            )
            z = z + self.tri_att_start(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )
            z = z + self.tri_att_end(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_cuequiv_attn or use_kernels,
            )

        z = z + self.transition_z(z)
        return z
