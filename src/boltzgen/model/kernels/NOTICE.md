The Triton inference kernels in this package are adapted from Anthropic's
public biomolecular modeling optimization kits (`boltz2` and `common/opt_core`):

https://github.com/anthropics/uplifting-biomolecular-modeling/tree/f4f62fa6592ae4938d49b1757bea0cfeff9f468e

Copyright 2026 Anthropic, PBC. Licensed under the Apache License, Version 2.0;
see `LICENSE.anthropic`.

Adapted components:
- `kabsch.py`: FP64 Jacobi 3x3 Kabsch SVD kernel (`_kabsch3_kernel`) adapted
  from `boltz2/opt/forward/sampler/src/bz_sampler.py`.
- `dit.py`: Fused token DiffusionTransformer kernels (`_adaln_kernel`,
  `_gate_res_adaln_kernel`, `_ln_kernel`, `_swiglu_ab_kernel`,
  `_flash_bias_kernel`) adapted from `boltz2/opt/forward/sampler/src/bz_sampler_dit.py`
  and extended with multiplicity-deduplicated single conditioning (`cmult`) for
  BoltzGen batched diffusion.
- `atom.py`: Fused 3-layer AtomAttentionEncoder / AtomAttentionDecoder kernels
  (`_k_adaln_qkvg`, `_k_win_attn`, `_k_out_transition`, `_k_segmean`,
  `_k_gather_keys`, `_k_gather_rows`) adapted from
  `boltz2/opt/forward/atom/src/boltz_atom_kernels.py` and `boltz_atom.py`.
- `triattn.py`: Flash triangle attention kernel (`_bias_prep`, `_flash_triattn_fwd`)
  adapted from `common/opt_core/opt_core/kernels/flash_triattn.py`.
- `pair_bias.py`: One-pass LayerNorm + Linear + rearrange pair-bias kernel
  (`_pb_kernel`) adapted from `boltz2/opt/forward/pairfuse/bz_pairfuse.py`.

All adaptations are standalone, pure-Python + Triton modules targeting native
BoltzGen models with automatic PyTorch fallbacks for CPU, training mode, and
non-matching architectures. No precompiled binaries or external kit packages are
bundled.
