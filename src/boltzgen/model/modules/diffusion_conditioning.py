from __future__ import annotations

import torch
from torch import nn
from torch.nn import Module

from boltzgen.model.modules.encoders import (
    PairwiseConditioning,
    AtomEncoder,
)


def _invalidate_dc_cache_hook(module, _incompatible) -> None:
    module.invalidate_cache()


class DiffusionConditioning(Module):
    def __init__(
        self,
        token_s: int,
        token_z: int,
        atom_s: int,
        atom_z: int,
        atoms_per_window_queries: int = 32,
        atoms_per_window_keys: int = 128,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        token_transformer_depth: int = 24,
        token_transformer_heads: int = 8,
        atom_decoder_depth: int = 3,
        atom_decoder_heads: int = 4,
        atom_feature_dim: int = 128,
        conditioning_transition_layers: int = 2,
    ) -> None:
        super().__init__()

        self.pairwise_conditioner = PairwiseConditioning(
            token_z=token_z,
            dim_token_rel_pos_feats=token_z,
            num_transitions=conditioning_transition_layers,
        )

        self.atom_encoder = AtomEncoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            token_z=token_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_feature_dim=atom_feature_dim,
            structure_prediction=True,
        )

        self.atom_enc_proj_z = nn.ModuleList()
        for _ in range(atom_encoder_depth):
            self.atom_enc_proj_z.append(
                nn.Sequential(
                    nn.LayerNorm(atom_z),
                    nn.Linear(atom_z, atom_encoder_heads, bias=False),
                )
            )

        self.atom_dec_proj_z = nn.ModuleList()
        for _ in range(atom_decoder_depth):
            self.atom_dec_proj_z.append(
                nn.Sequential(
                    nn.LayerNorm(atom_z),
                    nn.Linear(atom_z, atom_decoder_heads, bias=False),
                )
            )

        self.token_trans_proj_z = nn.ModuleList()
        for _ in range(token_transformer_depth):
            self.token_trans_proj_z.append(
                nn.Sequential(
                    nn.LayerNorm(token_z),
                    nn.Linear(token_z, token_transformer_heads, bias=False),
                )
            )
        self._folded_proj_cache: dict[str, dict] = {}
        self.register_load_state_dict_post_hook(_invalidate_dc_cache_hook)

    def invalidate_cache(self) -> None:
        self._folded_proj_cache.clear()

    def train(self, mode: bool = True):
        if mode:
            self._folded_proj_cache.clear()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self._folded_proj_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _get_folded_proj(self, name: str) -> dict | None:
        layers = getattr(self, name)
        if not layers:
            return None
        dev = layers[0][1].weight.device
        if layers[0][1].weight.dtype == torch.float64:
            return None
        ver_entries = []
        for seq in layers:
            if not (
                isinstance(seq, nn.Sequential)
                and len(seq) == 2
                and isinstance(seq[0], nn.LayerNorm)
                and isinstance(seq[1], nn.Linear)
                and seq[0].weight is not None
                and seq[0].bias is not None
                and seq[1].bias is None
            ):
                return None
            if (
                seq[0].weight.is_inference()
                or seq[0].bias.is_inference()
                or seq[1].weight.is_inference()
            ):
                # Unversioned inference tensors cannot safely invalidate in-place mutations.
                return None
            ver_entries.append(
                (
                    seq[0].weight.data_ptr(),
                    seq[0].weight._version,
                    seq[0].weight.dtype,
                    seq[0].bias.data_ptr(),
                    seq[0].bias._version,
                    seq[0].bias.dtype,
                    seq[1].weight.data_ptr(),
                    seq[1].weight._version,
                    seq[1].weight.dtype,
                )
            )
        ver = tuple(ver_entries)
        cached = self._folded_proj_cache.get(name)
        if cached is not None and cached["device"] == dev and cached["ver"] == ver:
            return cached
        eps = float(layers[0][0].eps)
        c_in = int(layers[0][1].in_features)
        ws = []
        bs = []
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            for seq in layers:
                if float(seq[0].eps) != eps or int(seq[1].in_features) != c_in:
                    return None
                w = seq[1].weight.detach().float()
                ws.append(w * seq[0].weight.detach().float()[None, :])
                bs.append(w @ seq[0].bias.detach().float())
            w32 = torch.cat(ws, dim=0).contiguous()
            b32 = torch.cat(bs, dim=0).contiguous()
        entry = {
            "device": dev,
            "ver": ver,
            "c_in": c_in,
            "eps": eps,
            "w32": w32,
            "b32": b32,
        }
        self._folded_proj_cache[name] = entry
        return entry

    def _run_proj_list(
        self, x: torch.Tensor, name: str, *, use_kernels: bool = True
    ) -> torch.Tensor:
        from boltzgen.model.kernels import fast_kernels_disabled

        if (
            use_kernels
            and not self.training
            and not torch.is_grad_enabled()
            and x.dtype != torch.float64
            and not fast_kernels_disabled()
        ):
            folded = self._get_folded_proj(name)
            if folded is not None:
                c_in = folded["c_in"]
                eps = folded["eps"]
                dev_type = "cuda" if x.is_cuda else "cpu"
                lowp = None
                if torch.is_autocast_enabled(dev_type):
                    adt = torch.get_autocast_dtype(dev_type)
                    if adt in (torch.bfloat16, torch.float16):
                        lowp = adt
                with torch.autocast(device_type=dev_type, enabled=False):
                    # Always normalize in FP32 to match stock nn.LayerNorm under autocast.
                    xhat = nn.functional.layer_norm(
                        x.float(), (c_in,), None, None, eps
                    )
                    if lowp is not None:
                        w = folded.get(("w", lowp))
                        b = folded.get(("b", lowp))
                        if w is None:
                            w = folded[("w", lowp)] = folded["w32"].to(lowp)
                            b = folded[("b", lowp)] = folded["b32"].to(lowp)
                        return nn.functional.linear(xhat.to(lowp), w, b)
                    out = nn.functional.linear(xhat, folded["w32"], folded["b32"])
                    return out.to(x.dtype if x.is_floating_point() else torch.float32)

        layers = getattr(self, name)
        return torch.cat([layer(x) for layer in layers], dim=-1)

    def forward(
        self,
        s_trunk,  # Float['b n ts']
        z_trunk,  # Float['b n n tz']
        relative_position_encoding,  # Float['b n n tz']
        feats,
        *,
        use_kernels: bool = False,
    ):
        z = self.pairwise_conditioner(
            z_trunk,
            relative_position_encoding,
        )

        q, c, p, to_keys = self.atom_encoder(
            feats=feats,
            s_trunk=s_trunk,  # Float['b n ts'],
            z=z,  # Float['b n n tz'],
            use_kernels=use_kernels,
        )

        atom_enc_bias = self._run_proj_list(
            p, "atom_enc_proj_z", use_kernels=use_kernels
        )
        atom_dec_bias = self._run_proj_list(
            p, "atom_dec_proj_z", use_kernels=use_kernels
        )
        token_trans_bias = self._run_proj_list(
            z, "token_trans_proj_z", use_kernels=use_kernels
        )

        return (
            q,
            c,
            to_keys,
            atom_enc_bias,
            atom_dec_bias,
            token_trans_bias,
        )
