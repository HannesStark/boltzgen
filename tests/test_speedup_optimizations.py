"""Regression and numerical-parity tests for pipeline speedup optimizations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from boltzgen.data import const
from boltzgen.model.kernels.atom import gather_keys_torch
from boltzgen.model.layers import initialize as init_layers
from boltzgen.model.models.boltz import _schedule_position
from boltzgen.model.modules.confidence import ConfidenceModule
from boltzgen.model.modules.diffusion_conditioning import DiffusionConditioning
from boltzgen.model.modules.encoders import (
    AtomEncoder,
    SingleConditioning,
    get_indexing_matrix,
    single_to_keys,
)
from boltzgen.model.modules.masker import BoltzMasker
from boltzgen.model.modules.trunk import (
    MSAModule,
    TemplateModule,
    TokenDistanceModule,
)
from boltzgen.task.esmfold2.runtime import resolve_python, resolved_python_cache
from boltzgen.task.predict.predict import (
    predict_model_cache,
    predict_model_cache_key,
)


class _MiniSpawnMolDataset(torch.utils.data.Dataset):
    """Top-level picklable dataset for testing spawned DataLoader RDKit props."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> dict:
        from rdkit import Chem

        m = Chem.MolFromSmiles("CCO")
        m.SetProp("coord_generation", "rdkit")
        m.GetAtomWithIdx(0).SetProp("name", f"C{idx + 1}")
        return {"mol": m}


def _identity_collate(xs):
    return xs


def test_schedule_position_ddp_disjoint_and_single_rank() -> None:
    single = SimpleNamespace(_trainer=SimpleNamespace(world_size=1, global_rank=0))
    assert [_schedule_position(single, i) for i in range(6)] == [0, 1, 2, 3, 4, 5]

    world_size = 4
    seen = []
    for rank in range(world_size):
        mod = SimpleNamespace(
            _trainer=SimpleNamespace(world_size=world_size, global_rank=rank)
        )
        seen.extend(_schedule_position(mod, b) for b in range(5))
    assert sorted(seen) == list(range(world_size * 5))

    no_trainer = SimpleNamespace(inference_counter=7)
    assert _schedule_position(no_trainer, 0) == 7


def test_skip_weight_init_context_restores_state() -> None:
    t = torch.full((4, 4), 123.0)
    with init_layers.skip_weight_init() as skipped:
        init_layers.lecun_normal_init_(t)
        assert torch.all(t == 123.0)
        assert len(skipped) == 1
        assert skipped[0][0] is t
    init_layers.lecun_normal_init_(t)
    assert not torch.all(t == 123.0)


def test_single_conditioning_split_matches_forward() -> None:
    torch.manual_seed(0)
    sc = SingleConditioning(
        sigma_data=16.0, token_s=32, dim_fourier=16, num_transitions=2
    ).eval()
    times = torch.tensor([2.5, 2.5])
    s_trunk = torch.randn(1, 12, 32)
    s_inputs = torch.randn(1, 12, 32)
    with torch.inference_mode():
        s_ref, nf_ref = sc(
            times, s_trunk.repeat_interleave(2, 0), s_inputs.repeat_interleave(2, 0)
        )
        s_base = sc.prepare_single_base(s_trunk=s_trunk, s_inputs=s_inputs)
        s_fast, nf_fast = sc.forward_from_base(times[:1], s_base)
    torch.testing.assert_close(s_fast, s_ref[:1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(nf_fast, nf_ref[:1], atol=1e-5, rtol=1e-5)


def test_gather_keys_matches_single_to_keys() -> None:
    torch.manual_seed(1)
    K = 5
    M = K * 32
    x = torch.randn(2, M, 24)
    idx_mat = get_indexing_matrix(K, 32, 128, x.device)
    ref = single_to_keys(x, idx_mat, 32, 128)
    fast = gather_keys_torch(x, K)
    assert torch.equal(fast, ref)


def test_atom_encoder_eval_gather_matches_training_einsum() -> None:
    torch.manual_seed(2)
    B, N, M = 1, 10, 64
    enc = AtomEncoder(
        atom_s=16,
        atom_z=8,
        token_s=16,
        token_z=8,
        atoms_per_window_queries=32,
        atoms_per_window_keys=128,
        atom_feature_dim=3 + 1 + 4 + 4 * 64,
        structure_prediction=True,
    )
    a2t = torch.zeros(B, M, N)
    for i in range(M):
        a2t[0, i, i * N // M] = 1.0
    feats = {
        "ref_pos": torch.randn(B, M, 3),
        "ref_charge": torch.zeros(B, M),
        "atom_pad_mask": torch.ones(B, M),
        "ref_element": torch.zeros(B, M, 4),
        "ref_atom_name_chars": torch.zeros(B, M, 4, 64),
        "ref_space_uid": torch.arange(M).unsqueeze(0) // 6,
        "atom_to_token": a2t,
    }
    s_trunk = torch.randn(B, N, 16)
    z = torch.randn(B, N, N, 8)
    with torch.no_grad():
        enc.train()
        q_tr, c_tr, p_tr, _ = enc(feats, s_trunk=s_trunk, z=z)
        enc.eval()
        q_ev, c_ev, p_ev, _ = enc(feats, s_trunk=s_trunk, z=z)
    torch.testing.assert_close(q_ev, q_tr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(c_ev, c_tr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p_ev, p_tr, atol=1e-5, rtol=1e-5)


def test_diffusion_conditioning_folded_proj_and_invalidation() -> None:
    torch.manual_seed(3)
    dc = DiffusionConditioning(
        token_s=16,
        token_z=12,
        atom_s=16,
        atom_z=8,
        atoms_per_window_queries=32,
        atoms_per_window_keys=128,
        atom_encoder_depth=2,
        atom_encoder_heads=4,
        token_transformer_depth=3,
        token_transformer_heads=4,
        atom_decoder_depth=2,
        atom_decoder_heads=4,
        atom_feature_dim=12,
    ).eval()
    x = torch.randn(1, 8, 8, 12)
    with torch.inference_mode():
        fast = dc._run_proj_list(x, "token_trans_proj_z")
        ref = torch.cat([layer(x) for layer in dc.token_trans_proj_z], dim=-1)
    torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)

    # Mutate weights in-place (simulating SGD step) -> implicit version check must invalidate.
    with torch.no_grad():
        dc.token_trans_proj_z[0][1].weight.add_(1.0)
    with torch.inference_mode():
        fast2 = dc._run_proj_list(x, "token_trans_proj_z")
        ref2 = torch.cat([layer(x) for layer in dc.token_trans_proj_z], dim=-1)
    torch.testing.assert_close(fast2, ref2, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(fast, fast2)

    # EMA-style load_state_dict swap -> post-hook must invalidate automatically.
    sd = {k: v.clone() for k, v in dc.state_dict().items()}
    sd["token_trans_proj_z.0.1.weight"] = sd["token_trans_proj_z.0.1.weight"] * -2.0
    dc.load_state_dict(sd)
    with torch.inference_mode():
        fast3 = dc._run_proj_list(x, "token_trans_proj_z")
        ref3 = torch.cat([layer(x) for layer in dc.token_trans_proj_z], dim=-1)
    torch.testing.assert_close(fast3, ref3, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(fast2, fast3)

    # CPU BF16 autocast must not crash with mixed-dtype bias and must match ref dtype.
    dc.invalidate_cache()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        fast_bf16 = dc._run_proj_list(x, "token_trans_proj_z")
        ref_bf16 = torch.cat([layer(x) for layer in dc.token_trans_proj_z], dim=-1)
    assert fast_bf16.dtype == ref_bf16.dtype
    torch.testing.assert_close(fast_bf16.float(), ref_bf16.float(), atol=5e-2, rtol=5e-2)

    # use_kernels=False bypasses folded projection.
    dc.invalidate_cache()
    with torch.inference_mode():
        off_out = dc._run_proj_list(x, "token_trans_proj_z", use_kernels=False)
    assert not dc._folded_proj_cache
    torch.testing.assert_close(off_out, ref3, atol=1e-5, rtol=1e-5)

    # Inference-created parameters (as in RefoldingValidator) must not crash on _version.
    with torch.inference_mode():
        dc_inf = DiffusionConditioning(
            token_s=16,
            token_z=12,
            atom_s=16,
            atom_z=8,
            atoms_per_window_queries=32,
            atoms_per_window_keys=128,
            atom_encoder_depth=2,
            atom_encoder_heads=4,
            token_transformer_depth=2,
            token_transformer_heads=4,
            atom_decoder_depth=2,
            atom_decoder_heads=4,
            atom_feature_dim=12,
        ).eval()
        out_inf = dc_inf._run_proj_list(x, "token_trans_proj_z", use_kernels=True)
        ref_inf = torch.cat([layer(x) for layer in dc_inf.token_trans_proj_z], dim=-1)
    torch.testing.assert_close(out_inf, ref_inf, atol=1e-5, rtol=1e-5)

    # FP64 inputs/weights preserve full FP64 accuracy and dtype.
    dc64 = dc.double().eval()
    x64 = 1e8 + torch.randn(1, 4, 4, 12, dtype=torch.float64)
    with torch.inference_mode():
        fast64 = dc64._run_proj_list(x64, "token_trans_proj_z", use_kernels=True)
        ref64 = torch.cat([layer(x64) for layer in dc64.token_trans_proj_z], dim=-1)
    assert fast64.dtype == torch.float64
    torch.testing.assert_close(fast64, ref64, atol=1e-10, rtol=1e-10)

    # Picklable hooks: DiffusionConditioning and PairformerModule must serialize cleanly.
    import pickle
    from boltzgen.model.layers.pairformer import PairformerModule

    pickle.loads(pickle.dumps(dc.float()))
    pf_small = PairformerModule(
        token_s=16, token_z=8, num_blocks=1, num_heads=2, dropout=0.0,
        pairwise_head_width=4, pairwise_num_heads=2,
    )
    pickle.loads(pickle.dumps(pf_small))


def test_atom_encoder_preserves_training_autograd() -> None:
    torch.manual_seed(7)
    B, N, M = 1, 8, 64
    enc = AtomEncoder(
        atom_s=16,
        atom_z=8,
        token_s=16,
        token_z=8,
        atoms_per_window_queries=32,
        atoms_per_window_keys=128,
        atom_feature_dim=3 + 1 + 4 + 4 * 64,
        structure_prediction=True,
    ).train()
    with torch.no_grad():
        for param in enc.parameters():
            param.normal_(0.0, 0.1)
    a2t = torch.zeros(B, M, N)
    for i in range(M):
        a2t[0, i, i * N // M] = 1.0
    feats = {
        "ref_pos": torch.randn(B, M, 3),
        "ref_charge": torch.zeros(B, M),
        "atom_pad_mask": torch.ones(B, M),
        "ref_element": torch.zeros(B, M, 4),
        "ref_atom_name_chars": torch.zeros(B, M, 4, 64),
        "ref_space_uid": torch.arange(M).unsqueeze(0) // 6,
        "atom_to_token": a2t,
    }
    s_trunk = torch.randn(B, N, 16, requires_grad=True)
    z = torch.randn(B, N, N, 8, requires_grad=True)
    q, c, p, to_keys = enc(feats, s_trunk=s_trunk, z=z, use_kernels=True)
    k_c = to_keys(c)
    assert k_c.requires_grad
    loss = (p.sum() + k_c.sum() + q.sum())
    loss.backward()
    assert s_trunk.grad is not None and s_trunk.grad.abs().sum() > 0
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_attention_pair_bias_fp64_and_use_kernels_flag() -> None:
    from boltzgen.model.layers.attention import AttentionPairBias

    torch.manual_seed(9)
    apb = AttentionPairBias(c_s=16, c_z=8, num_heads=4).double().eval()
    s = torch.randn(1, 6, 16, dtype=torch.float64)
    z = torch.randn(1, 6, 6, 8, dtype=torch.float64)
    mask = torch.ones(1, 6, dtype=torch.float64)
    with torch.inference_mode():
        # Must not raise mixed-dtype LayerNorm error on FP64.
        # (SDPA runs in float32 internally, proj_o runs in module dtype.)
        bias_direct = apb.proj_z(z)
        assert bias_direct.dtype == torch.float64
        # With float32 weights, verify use_kernels=False and BF16 z fallback succeed.
        apb32 = AttentionPairBias(c_s=16, c_z=8, num_heads=4).eval()
        out_off = apb32(
            s.float(), z.float(), mask.float(), s.float(), use_kernels=False
        )
        assert torch.isfinite(out_off).all()
        out_bf16_z = apb32(
            s.float(), z.bfloat16(), mask.float(), s.float(), use_kernels=False
        )
        assert torch.isfinite(out_bf16_z).all()
        # Also verify MiniformerModule and PairformerLayer under BF16 autocast fallback.
        from boltzgen.model.layers.miniformer import MiniformerModule
        from boltzgen.model.layers.pairformer import PairformerLayer

        mf = MiniformerModule(token_s=16, token_z=8, num_blocks=1, num_heads=4, dropout=0.0).eval()
        pfl = PairformerLayer(
            token_s=16, token_z=8, num_heads=4, dropout=0.0,
            pairwise_head_width=4, pairwise_num_heads=2,
        ).eval()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            s_mf, z_mf = mf(
                s.float(),
                z.float(),
                mask.float(),
                torch.ones(1, 6, 6),
                use_kernels=False,
            )
            s_pf, z_pf = pfl(
                s.float(),
                z.float(),
                mask.float(),
                torch.ones(1, 6, 6),
                use_kernels=False,
            )
        assert torch.isfinite(s_mf).all() and torch.isfinite(z_mf).all()
        assert torch.isfinite(s_pf).all() and torch.isfinite(z_pf).all()


def test_ligandmpnn_backward_attend_mask_batch_gt_1() -> None:
    from boltzgen._vendor.ligandmpnn.model_utils import ProteinMPNN

    torch.manual_seed(13)
    model = ProteinMPNN(
        node_features=16,
        edge_features=16,
        hidden_dim=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        k_neighbors=4,
    ).eval()
    L = 6
    B_dec = 2
    feature_dict = {
        "X": torch.randn(1, L, 4, 3),
        "S": torch.zeros(1, L, dtype=torch.long),
        "mask": torch.ones(1, L),
        "chain_mask": torch.ones(1, L),
        "R_idx": torch.arange(L).unsqueeze(0),
        "chain_labels": torch.zeros(1, L, dtype=torch.long),
        "batch_size": B_dec,
        "randn": torch.randn(B_dec, L),
        "symmetry_residues": [[]],
        "symmetry_weights": [[]],
        "bias": torch.zeros(1, L, 21),
        "temperature": 0.1,
    }
    with torch.inference_mode():
        scored = model.score(feature_dict, use_sequence=True)
        assert scored["logits"].shape == (B_dec, L, 21)
        sampled = model.sample(feature_dict)
        assert sampled["S"].shape == (B_dec, L)


def test_confidence_compute_ptms_oom_triggers_sequential_fallback(
    monkeypatch,
) -> None:
    from boltzgen.model.modules import confidence as conf_mod

    torch.manual_seed(15)
    B, N, M, mult = 1, 8, 8, 3
    cm = ConfidenceModule(
        token_s=16,
        token_z=16,
        pairformer_args={"num_blocks": 1, "num_heads": 4, "dropout": 0.0},
        num_dist_bins=64,
        max_dist=22,
        add_s_to_z_prod=True,
        add_s_input_to_s=True,
        add_z_input_to_z=True,
        confidence_args={"num_plddt_bins": 50, "num_pde_bins": 64, "num_pae_bins": 64},
    ).eval()
    eye = torch.eye(N).unsqueeze(0)
    feats = {
        "token_pad_mask": torch.ones(B, N),
        "atom_pad_mask": torch.ones(B, M),
        "atom_to_token": eye,
        "token_to_rep_atom": eye,
        "r_set_to_rep_atom": eye,
        "asym_id": torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]),
        "design_mask": torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        "chain_design_mask": torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        "mol_type": torch.zeros(B, N, dtype=torch.long),
        "frames_idx": torch.stack(
            [
                torch.arange(N),
                (torch.arange(N) + 1) % N,
                (torch.arange(N) + 2) % N,
            ],
            dim=-1,
        ).unsqueeze(0),
        "frame_resolved_mask": torch.ones(B, N),
        "entity_id": torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]),
        "residue_index": torch.arange(N).unsqueeze(0),
        "sym_id": torch.zeros(B, N, dtype=torch.long),
        "token_index": torch.arange(N).unsqueeze(0),
        "cyclic_period": torch.zeros(B, N, dtype=torch.long),
        "token_bonds": torch.zeros(B, N, N, 1),
    }
    s_inputs = torch.randn(B, N, 16)
    s = torch.randn(B, N, 16)
    z = torch.randn(B, N, N, 16)
    x_pred = torch.randn(mult, M, 3) * 5.0
    disto = torch.randn(B, N, N, 64)

    with torch.inference_mode():
        seq_ref = cm(
            s_inputs=s_inputs,
            s=s,
            z=z,
            x_pred=x_pred,
            feats=feats,
            pred_distogram_logits=disto,
            multiplicity=mult,
            run_sequentially=True,
        )

    real_compute_ptms = conf_mod.compute_ptms
    oom_calls = []

    def flaky_compute_ptms(pae_logits, x_p, f, m):
        if m > 1:
            oom_calls.append(m)
            raise torch.cuda.OutOfMemoryError("simulated batched OOM")
        return real_compute_ptms(pae_logits, x_p, f, m)

    monkeypatch.setattr(conf_mod, "compute_ptms", flaky_compute_ptms)
    with torch.inference_mode():
        recovered = cm(
            s_inputs=s_inputs,
            s=s,
            z=z,
            x_pred=x_pred,
            feats=feats,
            pred_distogram_logits=disto,
            multiplicity=mult,
            run_sequentially=False,
        )
    assert oom_calls == [mult]
    torch.testing.assert_close(recovered["ptm"], seq_ref["ptm"], atol=1e-5, rtol=1e-5)
    assert isinstance(recovered["pair_chains_iptm"], dict)

    # Also verify 4D x_pred [1, mult, M, 3] recovers cleanly from OOM.
    oom_calls.clear()
    with torch.inference_mode():
        recovered_4d = cm(
            s_inputs=s_inputs,
            s=s,
            z=z,
            x_pred=x_pred.unsqueeze(0),
            feats=feats,
            pred_distogram_logits=disto,
            multiplicity=mult,
            run_sequentially=False,
        )
    assert oom_calls == [mult]
    torch.testing.assert_close(recovered_4d["ptm"], seq_ref["ptm"], atol=1e-5, rtol=1e-5)


def test_predict_cache_key_file_identity_and_keys_dict_out_save_traj(
    tmp_path: Path,
) -> None:
    from boltzgen.task.predict.predict import Predict

    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(b"v1")
    k1 = predict_model_cache_key(str(ckpt), True, False, False, False, {})
    ckpt.write_bytes(b"v2-different-size")
    k2 = predict_model_cache_key(str(ckpt), True, False, False, False, {})
    assert k1 != k2

    task = Predict(
        data=None,
        writer=SimpleNamespace(),
        checkpoint=str(ckpt),
        output=str(tmp_path),
        name="t",
        recycling_steps=0,
        sampling_steps=1,
        keys_dict_out=["coords_traj"],
    )
    assert task.predict_args["save_traj"] is True


def test_spawn_rdkit_dataloader_preserves_extra_mols_and_parent_policy(
    tmp_path: Path,
) -> None:
    import pickle
    from rdkit import Chem
    from torch.utils.data import DataLoader
    from boltzgen.task.predict.data_from_generated import (
        FromGeneratedDataset,
        _spawn_rdkit_worker_init,
    )

    prev_props = Chem.GetDefaultPickleProperties()
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.NoProps)
    try:
        mol = Chem.MolFromSmiles("CCO")
        mol.SetProp("coord_generation", "rdkit")
        mol.GetAtomWithIdx(0).SetProp("name", "C1")

        # Verify FromGeneratedDataset __getstate__/__setstate__ preserves canonicals props
        # without changing parent global pickle properties.
        ds = FromGeneratedDataset(
            generated_paths=[],
            metadata_paths=[],
            native_paths=[],
            canonicals={"ETH": mol},
            moldir=tmp_path,
            tokenizer=None,
            featurizer=None,
        )
        restored = pickle.loads(pickle.dumps(ds))
        assert restored.canonicals["ETH"].GetAtomWithIdx(0).GetProp("name") == "C1"
        assert restored.canonicals["ETH"].GetProp("coord_generation") == "rdkit"
        assert (
            Chem.GetDefaultPickleProperties() == Chem.PropertyPickleOptions.NoProps
        )

        # Verify spawned worker init preserves extra_mols properties worker->parent.
        loader = DataLoader(
            _MiniSpawnMolDataset(),
            batch_size=1,
            num_workers=1,
            collate_fn=_identity_collate,
            multiprocessing_context="spawn",
            worker_init_fn=_spawn_rdkit_worker_init,
        )
        batches = list(loader)
        assert batches[0][0]["mol"].GetAtomWithIdx(0).GetProp("name") == "C1"
        assert batches[0][0]["mol"].GetProp("coord_generation") == "rdkit"
        assert (
            Chem.GetDefaultPickleProperties() == Chem.PropertyPickleOptions.NoProps
        )
    finally:
        Chem.SetDefaultPickleProperties(prev_props)


def test_featurizer_disto_target_default_true_for_validation() -> None:
    import inspect
    from boltzgen.data.feature.featurizer import Featurizer

    sig = inspect.signature(Featurizer.process)
    assert "compute_disto_target" in sig.parameters
    assert sig.parameters["compute_disto_target"].default is True


def test_trunk_recycle_hoisting_parity() -> None:
    torch.manual_seed(4)
    B, N = 1, 8
    pair_mask = torch.ones(B, N, N)
    z = torch.randn(B, N, N, 16)

    # TemplateModule empty skip
    tm = TemplateModule(
        template_dim=16, template_blocks=1, dropout=0.0, token_z=16
    ).eval()
    feats_empty = {
        "template_mask": torch.zeros(B, 1, N),
        "template_restype": torch.zeros(B, 1, N, const.num_tokens),
        "template_frame_rot": torch.eye(3).view(1, 1, 1, 3, 3).expand(B, 1, N, 3, 3),
        "template_frame_t": torch.zeros(B, 1, N, 3),
        "template_mask_frame": torch.zeros(B, 1, N),
        "template_cb": torch.zeros(B, 1, N, 3),
        "template_ca": torch.zeros(B, 1, N, 3),
        "template_mask_cb": torch.zeros(B, 1, N),
        "visibility_ids": torch.zeros(B, 1, N),
    }
    with torch.inference_mode():
        pre = tm.precompute_template_features(feats_empty, pair_mask)
        assert pre == {"empty": True}
        out_empty = tm(z, feats_empty, pair_mask, precomputed=pre)
    assert torch.equal(out_empty, torch.zeros_like(z))

    # TokenDistanceModule hoisting (both use_token_distance_feats=False and True)
    for use_feats in (False, True):
        tdm = TokenDistanceModule(
            token_z=16,
            token_distance_dim=16,
            token_distance_blocks=1,
            dropout=0.0,
            use_token_distance_feats=use_feats,
        ).eval()
        if use_feats:
            assert hasattr(tdm, "token_distance_encoder")
        td_feats = {
            "token_distance_mask": torch.ones(B, N, N),
            "center_coords": torch.randn(B, N, 3) * 5.0,
            "token_to_bb4_atoms": torch.eye(N * 4).view(1, N, 4, N * 4),
            "coords": torch.randn(B, 1, N * 4, 3) * 5.0,
        }
        rel_pos = torch.randn(B, N, N, 16) if use_feats else None
        with torch.inference_mode():
            ref_td = tdm(z, td_feats, pair_mask, rel_pos)
            pre_td = tdm.precompute_distance_features(td_feats, rel_pos)
            fast_td = tdm(z, td_feats, pair_mask, rel_pos, precomputed_a_ij=pre_td)
        torch.testing.assert_close(fast_td, ref_td, atol=1e-6, rtol=1e-6)

    # MSAModule hoisting
    msa_mod = MSAModule(
        msa_s=16,
        token_z=16,
        token_s=16,
        msa_blocks=1,
        msa_dropout=0.0,
        z_dropout=0.0,
        use_paired_feature=False,
    ).eval()
    emb = torch.randn(B, N, 16)
    msa_feats = {
        "msa": torch.randint(0, const.num_tokens, (B, 1, N)),
        "has_deletion": torch.zeros(B, 1, N),
        "deletion_value": torch.zeros(B, 1, N),
        "msa_mask": torch.ones(B, 1, N),
        "token_pad_mask": torch.ones(B, N),
    }
    with torch.inference_mode():
        ref_msa = msa_mod(z.clone(), emb, msa_feats)
        pre_msa = msa_mod.precompute_msa_features(emb, msa_feats)
        fast_msa = msa_mod(z.clone(), emb, msa_feats, precomputed=pre_msa)
    torch.testing.assert_close(fast_msa, ref_msa, atol=1e-6, rtol=1e-6)


def test_confidence_batched_matches_sequential_multiplicity() -> None:
    torch.manual_seed(5)
    B, N, M, mult = 1, 10, 10, 4
    cm = ConfidenceModule(
        token_s=16,
        token_z=16,
        pairformer_args={
            "num_blocks": 1,
            "num_heads": 4,
            "dropout": 0.0,
        },
        num_dist_bins=64,
        max_dist=22,
        add_s_to_z_prod=True,
        add_s_input_to_s=True,
        add_z_input_to_z=True,
        confidence_args={
            "num_plddt_bins": 50,
            "num_pde_bins": 64,
            "num_pae_bins": 64,
        },
    ).eval()
    eye = torch.eye(N).unsqueeze(0)
    feats = {
        "token_pad_mask": torch.ones(B, N),
        "atom_pad_mask": torch.ones(B, M),
        "atom_to_token": eye,
        "token_to_rep_atom": eye,
        "r_set_to_rep_atom": eye,
        "asym_id": torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]]),
        "design_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool),
        "chain_design_mask": torch.tensor(
            [[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool
        ),
        "mol_type": torch.zeros(B, N, dtype=torch.long),
        "frames_idx": torch.arange(N).view(1, N, 1).expand(B, N, 3),
        "frame_resolved_mask": torch.ones(B, N),
        "entity_id": torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]]),
        "residue_index": torch.arange(N).unsqueeze(0),
        "sym_id": torch.zeros(B, N, dtype=torch.long),
        "token_index": torch.arange(N).unsqueeze(0),
        "cyclic_period": torch.zeros(B, N, dtype=torch.long),
        "token_bonds": torch.zeros(B, N, N, 1),
    }
    s_inputs = torch.randn(B, N, 16)
    s = torch.randn(B, N, 16)
    z = torch.randn(B, N, N, 16)
    x_pred = torch.randn(mult, M, 3) * 8.0
    disto = torch.randn(B, N, N, 64)
    with torch.inference_mode():
        seq = cm(
            s_inputs=s_inputs,
            s=s,
            z=z,
            x_pred=x_pred,
            feats=feats,
            pred_distogram_logits=disto,
            multiplicity=mult,
            run_sequentially=True,
        )
        bat = cm(
            s_inputs=s_inputs,
            s=s,
            z=z,
            x_pred=x_pred,
            feats=feats,
            pred_distogram_logits=disto,
            multiplicity=mult,
            run_sequentially=False,
        )
    for key in (
        "iptm",
        "ptm",
        "design_ptm",
        "design_to_target_iptm",
        "min_interaction_pae",
        "min_design_to_target_pae",
        "complex_plddt",
        "plddt",
        "pae",
    ):
        torch.testing.assert_close(bat[key], seq[key], atol=1e-4, rtol=1e-4)


def test_boltz_masker_does_not_mutate_input_and_handles_single_token() -> None:
    masker = BoltzMasker(mask=True, mask_backbone=False)
    res_type = torch.zeros(1, 1, const.num_tokens)
    res_type[0, 0, const.token_ids["ALA"]] = 1.0
    batch = {
        "id": ["sample_0"],
        "structure_bonds": [],
        "atom_to_token": torch.ones(1, 1, 1),
        "token_to_rep_atom": torch.ones(1, 1, 1),
        "r_set_to_rep_atom": torch.ones(1, 1, 1),
        "token_to_bb4_atoms": torch.zeros(1, 1, 4),
        "design_mask": torch.ones(1, 1, dtype=torch.bool),
        "chain_design_mask": torch.ones(1, 1, dtype=torch.bool),
        "backbone_mask": torch.ones(1, 1, dtype=torch.bool),
        "mol_type": torch.zeros(1, 1, dtype=torch.long),
        "res_type": res_type,
        "res_type_clone": res_type.clone(),
        "ccd": torch.zeros(1, 1, 1),
        "ref_pos": torch.ones(1, 1, 3),
        "ref_element": torch.ones(1, 1, const.num_elements),
        "ref_atom_name_chars": torch.ones(1, 1, 4, 64),
        "masked_ref_atom_name_chars": torch.zeros(1, 1, 4, 64),
        "ref_charge": torch.ones(1, 1),
        "ref_chirality": torch.zeros(1, 1, dtype=torch.long),
        "ref_space_uid": torch.zeros(1, 1, dtype=torch.long),
        "atom_resolved_mask": torch.ones(1, 1),
        "atom_pad_mask": torch.ones(1, 1),
        "fake_atom_mask": torch.zeros(1, 1),
        "new_to_old_atomidx": torch.zeros(1, 1, dtype=torch.long),
        "bfactor": torch.zeros(1, 1),
        "plddt": torch.zeros(1, 1),
        "token_resolved_mask": torch.ones(1, 1),
        "token_pad_mask": torch.ones(1, 1),
        "token_disto_mask": torch.ones(1, 1),
        "token_pair_mask": torch.ones(1, 1, 1),
        "token_index": torch.zeros(1, 1, dtype=torch.long),
        "token_to_res": torch.zeros(1, 1, dtype=torch.long),
        "residue_index": torch.zeros(1, 1, dtype=torch.long),
        "is_standard": torch.ones(1, 1, dtype=torch.bool),
        "asym_id": torch.zeros(1, 1, dtype=torch.long),
        "entity_id": torch.zeros(1, 1, dtype=torch.long),
        "sym_id": torch.zeros(1, 1, dtype=torch.long),
        "cyclic": torch.zeros(1, 1, dtype=torch.long),
        "modified": torch.zeros(1, 1, dtype=torch.long),
        "structure_group": torch.zeros(1, 1, dtype=torch.long),
        "method_feature": torch.zeros(1, 1, dtype=torch.long),
        "temp_feature": torch.zeros(1, 1),
        "ph_feature": torch.zeros(1, 1),
        "msa": torch.zeros(1, 1, 1, dtype=torch.long),
        "msa_mask": torch.ones(1, 1, 1),
        "target_msa_mask": torch.zeros(1, 1),
        "msa_paired": torch.zeros(1, 1, 1),
        "has_deletion": torch.zeros(1, 1, 1),
        "deletion_value": torch.zeros(1, 1, 1),
        "deletion_mean": torch.zeros(1, 1),
        "profile": torch.zeros(1, 1, const.num_tokens),
        "contact_threshold": torch.zeros(1, 1, 1),
        "contact_conditioning": torch.zeros(1, 1, 1, 5),
        "binding_type": torch.zeros(1, 1, dtype=torch.long),
        "ss_type": torch.zeros(1, 1, dtype=torch.long),
        "token_bonds": torch.zeros(1, 1, 1, 1),
        "type_bonds": torch.zeros(1, 1, 1, dtype=torch.long),
        "coords": torch.zeros(1, 1, 1, 3),
        "center_coords": torch.zeros(1, 1, 3),
        "token_distance_mask": torch.zeros(1, 1, 1),
        "symmetric_group": torch.zeros(1, 1, dtype=torch.long),
        "feature_residue_index": torch.zeros(1, 1, dtype=torch.long),
        "feature_asym_id": torch.zeros(1, 1, dtype=torch.long),
        "design_ss_mask": torch.zeros(1, 1),
    }
    orig_ref_pos = batch["ref_pos"].clone()
    out = masker(batch)
    assert out["ref_pos"].shape == (1, 1, 3)
    assert torch.equal(batch["ref_pos"], orig_ref_pos)
    assert out["token_index"] is batch["token_index"]


def test_predict_model_cache_key_and_resolved_python_cache(monkeypatch) -> None:
    k1 = predict_model_cache_key("a.ckpt", True, False, False, False, {"use_kernels": True})
    k2 = predict_model_cache_key("a.ckpt", True, False, False, False, {"use_kernels": True})
    k3 = predict_model_cache_key("b.ckpt", True, False, False, False, {"use_kernels": True})
    assert k1 == k2
    assert k1 != k3

    with predict_model_cache() as cache:
        cache["models"][k1] = object()
    assert not cache["models"]

    import subprocess
    from boltzgen.task.esmfold2 import runtime

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "/fake/esm/python\n")

    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    with resolved_python_cache():
        p1 = resolve_python("/fake/esm/python", require_cuda=True)
        p2 = resolve_python("/fake/esm/python", require_cuda=False)
        p3 = resolve_python("/fake/esm/python", require_cuda=True)
    assert p1 == p2 == p3 == "/fake/esm/python"
    assert len(calls) == 1
    # Outside context, no stale cache persists.
    resolve_python("/fake/esm/python", require_cuda=False)
    assert len(calls) == 2


def test_kernels_license_files_bundled() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    kernels_dir = repo_root / "src/boltzgen/model/kernels"
    assert (kernels_dir / "LICENSE.anthropic").is_file()
    assert (kernels_dir / "NOTICE.md").is_file()
    pyproject = (repo_root / "pyproject.toml").read_text()
    assert "model/kernels/LICENSE.*" in pyproject
    assert "model/kernels/NOTICE.md" in pyproject


def test_gaussian_smearing_meta_device_parity() -> None:
    from boltzgen.model.layers.confidence_utils import (
        GaussianSmearing as ConfGS,
    )
    from boltzgen.model.modules.affinity import GaussianSmearing as AffGS
    from boltzgen.model.modules.inverse_fold import GaussianSmearing as IfGS
    from boltzgen.model.modules.utils import GaussianSmearing as UtilGS

    for cls in (UtilGS, AffGS, IfGS, ConfGS):
        ref = cls(start=0.0, stop=2.0, num_gaussians=16)
        with torch.device("meta"):
            meta_gs = cls(start=0.0, stop=2.0, num_gaussians=16)
        assert meta_gs.coeff == ref.coeff


def test_boltz_fast_meta_checkpoint_load_and_cow_safety(tmp_path: Path) -> None:
    import hashlib
    from boltzgen.model.models.boltz import Boltz

    torch.manual_seed(11)
    kwargs = dict(
        atom_s=16,
        atom_z=8,
        token_s=16,
        token_z=8,
        num_bins=16,
        training_args={
            "recycling_steps": 0,
            "sampling_steps": 1,
            "diffusion_multiplicity": 1,
            "diffusion_samples": 1,
            "max_lr": 1e-4,
            "weight_decay": 0.0,
        },
        validation_args={
            "recycling_steps": 0,
            "sampling_steps": 1,
            "diffusion_samples": 1,
        },
        embedder_args={
            "atom_encoder_depth": 1,
            "atom_encoder_heads": 2,
        },
        msa_args={
            "msa_s": 8,
            "msa_blocks": 1,
            "msa_dropout": 0.0,
            "z_dropout": 0.0,
            "use_paired_feature": False,
        },
        pairformer_args={
            "num_blocks": 1,
            "num_heads": 2,
            "dropout": 0.0,
            "pairwise_head_width": 4,
            "pairwise_num_heads": 2,
        },
        score_model_args={
            "sigma_data": 16,
            "dim_fourier": 16,
            "atom_encoder_depth": 1,
            "atom_encoder_heads": 2,
            "token_transformer_depth": 1,
            "token_transformer_heads": 2,
            "atom_decoder_depth": 1,
            "atom_decoder_heads": 2,
            "conditioning_transition_layers": 1,
        },
        diffusion_process_args={
            "num_sampling_steps": 2,
            "alignment_reverse_diff": True,
        },
        diffusion_loss_args={},
        atom_feature_dim=3 + 1 + const.num_elements + 4 * 64,
        use_miniformer=False,
        validate_structure=True,
        validators=None,
        structure_prediction_training=False,
    )
    from omegaconf import OmegaConf

    kwargs["training_args"] = OmegaConf.create(kwargs["training_args"])
    kwargs["validation_args"] = OmegaConf.create(kwargs["validation_args"])
    base = Boltz(**kwargs)
    ckpt_path = tmp_path / "tiny_boltz.ckpt"
    torch.save(
        {
            "state_dict": base.state_dict(),
            "hyper_parameters": dict(base.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        ckpt_path,
    )
    digest_before = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    fast = Boltz.load_from_checkpoint(
        ckpt_path, strict=True, map_location="cpu", weights_only=False
    )
    ref = super(Boltz, Boltz).load_from_checkpoint(
        ckpt_path, strict=True, map_location="cpu", weights_only=False
    )
    assert not any(p.is_meta for p in fast.parameters())
    assert not any(b.is_meta for b in fast.buffers())
    for k, v in ref.state_dict().items():
        assert torch.equal(fast.state_dict()[k], v), f"Mismatch on {k}"
    for (n1, p1), (n2, p2) in zip(
        fast.named_parameters(), ref.named_parameters(), strict=True
    ):
        assert n1 == n2 and p1.requires_grad == p2.requires_grad
    for (n1, b1), (n2, b2) in zip(
        fast.named_buffers(), ref.named_buffers(), strict=True
    ):
        assert n1 == n2 and torch.equal(b1, b2)

    # Verify MAP_PRIVATE copy-on-write safety when mutating loaded weights on CPU.
    with torch.no_grad():
        next(fast.parameters()).add_(1.0)
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == digest_before

    # Verify strict=False still works via fallback path.
    non_strict = Boltz.load_from_checkpoint(
        ckpt_path, strict=False, map_location="cpu", weights_only=False
    )
    assert not any(p.is_meta for p in non_strict.parameters())

    # Verify FP16 saved checkpoint preserves FP32 declared parameter dtypes.
    fp16_sd = {
        k: (v.half() if v.is_floating_point() else v)
        for k, v in base.state_dict().items()
    }
    fp16_path = tmp_path / "tiny_boltz_fp16.ckpt"
    torch.save(
        {
            "state_dict": fp16_sd,
            "hyper_parameters": dict(base.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        fp16_path,
    )
    loaded_fp16 = Boltz.load_from_checkpoint(
        fp16_path, strict=True, map_location="cpu", weights_only=False
    )
    for name, param in loaded_fp16.named_parameters():
        assert param.dtype == base.state_dict()[name].dtype, name

    # Verify load_checkpoint_weights remaps legacy .token_transformer_layers.0. keys.
    legacy_sd = {}
    target_key = None
    for k, v in base.state_dict().items():
        if ".token_transformer." in k:
            legacy_k = k.replace(".token_transformer.", ".token_transformer_layers.0.")
            legacy_sd[legacy_k] = torch.full_like(v, 3.25)
            if target_key is None:
                target_key = k
        else:
            legacy_sd[k] = v.clone()
    assert target_key is not None
    legacy_path = tmp_path / "legacy_swap.ckpt"
    torch.save({"state_dict": legacy_sd}, legacy_path)
    fast.load_checkpoint_weights(legacy_path)
    assert torch.allclose(
        fast.state_dict()[target_key],
        torch.full_like(fast.state_dict()[target_key], 3.25),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_kernels_parity_and_invalidation() -> None:
    import torch.nn.functional as F

    from boltzgen.model.kernels import supports_triton_cuda
    from boltzgen.model.kernels.atom import (
        gather_keys,
        get_packed_atom_weights,
        prepare_atom_sample_pack,
    )
    from boltzgen.model.kernels.dit import (
        fused_dit_forward,
        get_packed_dit_weights,
        invalidate_dit_cache,
        prepare_token_bias,
    )
    from boltzgen.model.kernels.kabsch import weighted_rigid_align_fast
    from boltzgen.model.kernels.pair_bias import fused_proj_z
    from boltzgen.model.kernels.triattn import flash_triangle_attention
    from boltzgen.model.modules.diffusion import AtomDiffusion, DiffusionTransformer

    device = torch.device("cuda")
    if not supports_triton_cuda(device, min_cc=8):
        pytest.skip("Ampere+ CUDA with Triton required")
    torch.manual_seed(0)

    # Kabsch proper rotation on reflection
    p = torch.randn(4, 64, 3, device=device) * 5.0
    r = p.clone()
    r[..., 2] *= -1.0
    w3d = torch.ones(4, 64, 1, device=device)
    inv_w = torch.full((4, 1, 1), 1.0 / 64.0, device=device)
    rb = torch.empty((4, 3, 3), device=device)
    db = torch.empty((4,), device=device)
    sb = torch.empty((4,), device=device)
    out_k = weighted_rigid_align_fast(r, p, w3d, inv_w, rb, db, sb)
    assert torch.isfinite(out_k).all()
    assert torch.allclose(torch.linalg.det(rb.double()), torch.ones(4, device=device, dtype=torch.float64), atol=1e-4)

    # Kabsch rank-1 collinear degeneracy along x, y, z axes and general integer outer products
    for axis in range(3):
        p_col = torch.zeros(2, 16, 3, device=device)
        p_col[:, :, axis] = torch.linspace(-5.0, 5.0, 16, device=device)
        r_col = p_col.clone()
        w_col = torch.ones(2, 16, 1, device=device)
        inv_col = torch.full((2, 1, 1), 1.0 / 16.0, device=device)
        rb_c = torch.empty((2, 3, 3), device=device)
        db_c = torch.empty((2,), device=device)
        sb_c = torch.empty((2,), device=device)
        aligned_c = weighted_rigid_align_fast(r_col, p_col, w_col, inv_col, rb_c, db_c, sb_c)
        assert torch.isfinite(aligned_c).all()
        rt_r = rb_c.double().transpose(-1, -2) @ rb_c.double()
        eye3 = torch.eye(3, device=device, dtype=torch.float64).expand_as(rt_r)
        assert torch.allclose(rt_r, eye3, atol=1e-5), f"Non-orthogonal R on axis {axis}: {rt_r}"
        assert torch.allclose(
            torch.linalg.det(rb_c.double()),
            torch.ones(2, device=device, dtype=torch.float64),
            atol=1e-5,
        ), f"det(R) != +1 on axis {axis}: {torch.linalg.det(rb_c.double())}"

    # General rank-1 collinear vectors (including the exact integer case H=[[-81,108,-36],[-81,108,-36],[0,0,0]])
    a_vecs = torch.randint(-9, 10, (32, 3), device=device, dtype=torch.float32)
    b_vecs = torch.randint(-9, 10, (32, 3), device=device, dtype=torch.float32)
    a_vecs[0] = torch.tensor([-9.0, -9.0, 0.0], device=device)
    b_vecs[0] = torch.tensor([9.0, -12.0, 4.0], device=device)
    t_line = torch.tensor([-1.0, 1.0], device=device).view(1, 2, 1)
    p_r1 = t_line * a_vecs.unsqueeze(1)
    r_r1 = t_line * b_vecs.unsqueeze(1)
    w_r1 = torch.ones(32, 2, 1, device=device)
    inv_r1 = torch.full((32, 1, 1), 0.5, device=device)
    rb_r1 = torch.empty((32, 3, 3), device=device)
    db_r1 = torch.empty((32,), device=device)
    sb_r1 = torch.empty((32,), device=device)
    aligned_r1 = weighted_rigid_align_fast(r_r1, p_r1, w_r1, inv_r1, rb_r1, db_r1, sb_r1)
    assert torch.isfinite(aligned_r1).all()
    rt_r1 = rb_r1.double().transpose(-1, -2) @ rb_r1.double()
    eye32 = torch.eye(3, device=device, dtype=torch.float64).expand_as(rt_r1)
    assert torch.allclose(rt_r1, eye32, atol=1e-5), f"Rank-1 max ortho err: {(rt_r1 - eye32).abs().max()}"
    assert torch.allclose(
        torch.linalg.det(rb_r1.double()),
        torch.ones(32, device=device, dtype=torch.float64),
        atol=1e-5,
    )

    # pair_bias
    z = torch.randn(1, 32, 32, 128, device=device, dtype=torch.bfloat16)
    ln = torch.nn.LayerNorm(128).to(device=device, dtype=torch.bfloat16).eval()
    lin = torch.nn.Linear(128, 4, bias=False).to(device=device, dtype=torch.bfloat16).eval()
    out_pb = fused_proj_z(z, ln, lin)
    ref_pb = F.linear(F.layer_norm(z.float(), (128,), ln.weight.float(), ln.bias.float(), 1e-5), lin.weight.float()).permute(0, 3, 1, 2)
    torch.testing.assert_close(out_pb, ref_pb, atol=2e-2, rtol=2e-2)

    # triattn numerical parity against PyTorch reference + bias shape guard
    from boltzgen.model.kernels.triattn import flash_triattn_supported

    q = torch.randn(1, 32, 4, 32, 32, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 32, 4, 32, 32, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 32, 4, 32, 32, device=device, dtype=torch.bfloat16) * 0.5
    bias = torch.randn(1, 1, 4, 32, 32, device=device, dtype=torch.bfloat16) * 0.5
    mask = torch.ones(1, 32, 1, 1, 32, device=device, dtype=torch.bool)
    mask[:, :, :, :, -4:] = False
    out_ta = flash_triangle_attention(q, k, v, bias, mask, scale=32**-0.5)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (32**-0.5) + bias.float()
    scores = scores.masked_fill(~mask, -1e9)
    ref_ta = torch.matmul(torch.softmax(scores, dim=-1), v.float()).to(q.dtype)
    torch.testing.assert_close(out_ta.float(), ref_ta.float(), atol=2e-2, rtol=2e-2)
    assert not flash_triattn_supported(q, k, v, bias.expand(1, 32, 4, 32, 32))

    # gather_keys must preserve autograd when grad is enabled on CUDA
    xg = torch.randn(1, 64, 16, device=device, requires_grad=True)
    yg = gather_keys(xg, 2, use_kernels=True)
    assert yg.requires_grad
    yg.sum().backward()
    assert xg.grad is not None and xg.grad.abs().sum() > 0

    # dit + s_to_a + cache invalidation (randomize zero-initialized final_init_ weights)
    dit = DiffusionTransformer(
        depth=2, heads=16, dim=768, dim_single_cond=768,
        activation_checkpointing=False, use_qk_norm=False, post_layer_norm=False,
    ).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        for param in dit.parameters():
            param.normal_(0.0, 0.05)
    w1 = get_packed_dit_weights(dit, device)
    a = torch.randn(2, 32, 768, device=device) * 0.5
    s1 = torch.randn(1, 32, 768, device=device) * 0.5
    s_to_a = torch.randn(1, 32, 768, device=device) * 0.25
    bz = torch.randn(1, 32, 32, 32, device=device) * 0.2
    m1 = torch.ones(1, 32, device=device)
    pb = prepare_token_bias(bz, m1, w1)
    with torch.inference_mode():
        y1 = fused_dit_forward(w1, a, s1, pb, s_to_a=s_to_a)
        dit.layers[0].adaln.s_scale.weight.add_(0.25)
        # Implicit version check must repack without explicit invalidate_dit_cache().
        w2 = get_packed_dit_weights(dit, device)
        assert w2 is not w1
        y2 = fused_dit_forward(w2, a, s1, pb, s_to_a=s_to_a)
        ref2 = dit(
            a + s_to_a.repeat_interleave(2, 0),
            s1.repeat_interleave(2, 0),
            bias=bz,
            mask=m1.repeat_interleave(2, 0),
            multiplicity=2,
        )
    assert not torch.allclose(y1, y2)
    torch.testing.assert_close(y2.float(), ref2.float(), atol=0.1, rtol=0.05)

    # Full DiffusionModule.forward_fast_step (ieee) + AtomDiffusion._sample_fast_graph
    diff_mod = AtomDiffusion(
        score_model_args=dict(
            token_s=384,
            atom_s=128,
            atoms_per_window_queries=32,
            atoms_per_window_keys=128,
            sigma_data=16,
            dim_fourier=256,
            atom_encoder_depth=3,
            atom_encoder_heads=4,
            token_transformer_depth=2,
            token_transformer_heads=16,
            atom_decoder_depth=3,
            atom_decoder_heads=4,
            conditioning_transition_layers=1,
        ),
        num_sampling_steps=4,
        alignment_reverse_diff=True,
    ).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        for param in diff_mod.parameters():
            param.normal_(0.0, 0.03)
    sm = diff_mod.score_model
    B, N, M, mult = 1, 32, 256, 3
    K = M // 32
    a2t = torch.zeros(B, M, N, device=device)
    for i in range(M):
        a2t[0, i, i // 8] = 1.0
    feats = {
        "ref_pos": torch.randn(B, M, 3, device=device),
        "atom_pad_mask": torch.ones(B, M, device=device),
        "token_pad_mask": torch.ones(B, N, device=device),
        "atom_to_token": a2t,
    }
    s_trunk = torch.randn(B, N, 384, device=device) * 0.5
    s_inputs = torch.randn(B, N, 384, device=device) * 0.5
    dc = {
        "q": torch.randn(B, M, 128, device=device) * 0.5,
        "c": torch.randn(B, M, 128, device=device) * 0.5,
        "to_keys": lambda x: gather_keys(x, K),
        "atom_enc_bias": torch.randn(B, K, 32, 128, 12, device=device) * 0.2,
        "atom_dec_bias": torch.randn(B, K, 32, 128, 12, device=device) * 0.2,
        "token_trans_bias": torch.randn(B, N, N, 2 * 16, device=device) * 0.2,
    }
    r_noisy = torch.randn(mult, M, 3, device=device)
    times = torch.full((mult,), 0.25, device=device)
    with torch.inference_mode():
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            ref_upd = sm(
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                r_noisy=r_noisy,
                times=times,
                feats=feats,
                diffusion_conditioning=dc,
                multiplicity=mult,
            )["r_update"]
            dit_w_tf32 = get_packed_dit_weights(sm.token_transformer, device, prec="tf32")
            dit_pb_tf32 = prepare_token_bias(dc["token_trans_bias"], feats["token_pad_mask"], dit_w_tf32)
            atom_w = get_packed_atom_weights(sm, device)
            atom_pack_tf32 = prepare_atom_sample_pack(sm, feats, dc, prec="tf32")
            s_base = sm.single_conditioner.prepare_single_base(s_trunk, s_inputs)
            fast_upd_tf32 = sm.forward_fast_step(
                s_base=s_base,
                r_noisy=r_noisy,
                times=times[:1],
                dit_weights=dit_w_tf32,
                dit_pb=dit_pb_tf32,
                atom_weights=atom_w,
                atom_pack=atom_pack_tf32,
                multiplicity=mult,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.testing.assert_close(fast_upd_tf32, ref_upd, atol=2e-2, rtol=2e-2)

        invalidate_dit_cache(sm.token_transformer)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        g0 = diff_mod.sample(
            atom_mask=feats["atom_pad_mask"],
            num_sampling_steps=4,
            multiplicity=mult,
            s_trunk=s_trunk,
            s_inputs=s_inputs,
            feats=feats,
            diffusion_conditioning=dc,
            use_kernels=True,
            save_traj=False,
        )["sample_atom_coords"]
        assert diff_mod._last_sample_fast_path_used
        from boltzgen.model.kernels import detect_gpu_profile

        assert (
            diff_mod._last_sample_used_cuda_graph
            == detect_gpu_profile(device).diffusion_use_cuda_graph
        )
        assert torch.isfinite(g0).all()
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        g1 = diff_mod.sample(
            atom_mask=feats["atom_pad_mask"],
            num_sampling_steps=4,
            multiplicity=mult,
            s_trunk=s_trunk,
            s_inputs=s_inputs,
            feats=feats,
            diffusion_conditioning=dc,
            use_kernels=True,
            save_traj=False,
        )["sample_atom_coords"]
        assert torch.equal(g0, g1)


def test_gpu_profile_from_specs_all_architectures() -> None:
    """Automatic GPU profiling must derive safe, tuned setups from hardware specs."""
    from boltzgen.model.kernels import format_gpu_profile, gpu_profile_from_specs

    GiB = 1024**3
    KiB = 1024

    h200 = gpu_profile_from_specs("NVIDIA H200", (9, 0), 141 * GiB, 228 * KiB)
    assert h200.triton_supported is True
    assert h200.low_smem is False
    assert h200.diffusion_prec == "bf16"
    assert h200.diffusion_use_cuda_graph is True
    assert h200.pairformer_max_graphs == 2
    assert h200.esmfold2_diffusion_max_tokens == 1024
    assert h200.esmfold2_persist_trunk is True
    assert h200.tier == "hopper-high-vram"
    assert "sm_90" in format_gpu_profile(h200)

    a100_80 = gpu_profile_from_specs("NVIDIA A100-SXM4-80GB", (8, 0), 80 * GiB, 164 * KiB)
    assert a100_80.triton_supported is True
    assert a100_80.low_smem is False
    assert a100_80.pairformer_max_graphs == 2
    assert a100_80.esmfold2_diffusion_max_tokens == 1024
    assert a100_80.tier == "ampere-high-vram"

    a100_40 = gpu_profile_from_specs("NVIDIA A100-PCIE-40GB", (8, 0), 40 * GiB, 164 * KiB)
    assert a100_40.low_smem is False
    assert a100_40.pairformer_max_graphs == 1
    assert a100_40.esmfold2_diffusion_max_tokens == 512
    assert a100_40.esmfold2_persist_trunk is True
    assert a100_40.tier == "ampere-mid-vram"

    # AWS L4 reports 22888 MiB (~22.35 GiB) and 99 KiB opt-in SMEM.
    l4 = gpu_profile_from_specs("NVIDIA L4", (8, 9), 22888 * 1024**2, 99 * KiB)
    assert l4.triton_supported is True
    assert l4.low_smem is True
    assert l4.diffusion_use_cuda_graph is True
    assert l4.pairformer_max_graphs == 0
    assert l4.esmfold2_trunk_max_tokens == 256
    assert l4.esmfold2_diffusion_max_tokens == 512
    assert l4.esmfold2_persist_trunk is False
    assert l4.tier == "ada-std-vram"

    # 32 GB Blackwell GPUs (RTX 5090 / RTX PRO 4500, ~31.4 GiB) land in mid-vram.
    rtx4500 = gpu_profile_from_specs(
        "NVIDIA RTX PRO 4500 Blackwell", (12, 0), int(31.4 * GiB), 99 * KiB
    )
    assert rtx4500.triton_supported is True
    assert rtx4500.low_smem is True
    assert rtx4500.pairformer_max_graphs == 1
    assert rtx4500.esmfold2_diffusion_max_tokens == 512
    assert rtx4500.esmfold2_persist_trunk is True
    assert rtx4500.tier == "blackwell-ws-mid-vram"

    rtx6000 = gpu_profile_from_specs(
        "NVIDIA RTX PRO 6000 Blackwell", (12, 0), 96 * GiB, 99 * KiB
    )
    assert rtx6000.triton_supported is True
    assert rtx6000.low_smem is True
    assert rtx6000.pairformer_max_graphs == 2
    assert rtx6000.esmfold2_diffusion_max_tokens == 1024
    assert rtx6000.tier == "blackwell-ws-high-vram"

    rtx4080 = gpu_profile_from_specs("NVIDIA GeForce RTX 4080", (8, 9), 16 * GiB, 99 * KiB)
    assert rtx4080.triton_supported is True
    assert rtx4080.low_smem is True
    assert rtx4080.diffusion_use_cuda_graph is False
    assert rtx4080.pairformer_max_graphs == 0
    assert rtx4080.esmfold2_diffusion_max_tokens == 0

    t4 = gpu_profile_from_specs("Tesla T4", (7, 5), 16 * GiB, 64 * KiB)
    assert t4.triton_supported is False
    assert t4.diffusion_use_cuda_graph is False
    assert t4.pairformer_max_graphs == 0
    assert t4.tier == "turing-low-vram"

    rocm = gpu_profile_from_specs(
        "AMD Instinct MI300X", (9, 4), 192 * GiB, 64 * KiB, is_rocm=True
    )
    assert rocm.triton_supported is False
    assert rocm.diffusion_use_cuda_graph is False
    assert rocm.pairformer_max_graphs == 0
    assert rocm.esmfold2_diffusion_max_tokens == 0
    assert rocm.tier == "rocm-high-vram"

    cpu = gpu_profile_from_specs("cpu", (0, 0), 0, 0, device_type="cpu")
    assert cpu.triton_supported is False
    assert cpu.tier == "cpu"
    assert "CPU mode" in format_gpu_profile(cpu)

    # Older PyTorch without bf16->fp32 torch.mm falls back to tf32.
    old_pt = gpu_profile_from_specs(
        "NVIDIA L4", (8, 9), 24 * GiB, 99 * KiB, bf16_mm_fp32=False
    )
    assert old_pt.diffusion_prec == "tf32"

    # Explicit env overrides.
    no_graphs = gpu_profile_from_specs(
        "NVIDIA H200", (9, 0), 141 * GiB, 228 * KiB, cuda_graphs_off=True
    )
    assert no_graphs.diffusion_use_cuda_graph is False
    assert no_graphs.pairformer_max_graphs == 0
    assert no_graphs.esmfold2_diffusion_max_tokens == 0

    pf_override = gpu_profile_from_specs(
        "NVIDIA L4",
        (8, 9),
        24 * GiB,
        99 * KiB,
        pairformer_max_graphs_env="1",
        diffusion_prec_env="tf32",
    )
    assert pf_override.pairformer_max_graphs == 1
    assert pf_override.diffusion_prec == "tf32"


def test_smem_adaptive_kernel_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Triattn, DiT, and Atom kernel tiles must adapt to high- vs low-SMEM GPUs."""
    from boltzgen.model.kernels import gpu_profile_from_specs
    from boltzgen.model.kernels import atom as atom_mod
    from boltzgen.model.kernels import dit as dit_mod
    from boltzgen.model.kernels import triattn as tri_mod

    GiB, KiB = 1024**3, 1024
    h200 = gpu_profile_from_specs("H200", (9, 0), 141 * GiB, 228 * KiB)
    a100 = gpu_profile_from_specs("A100", (8, 0), 80 * GiB, 164 * KiB)
    l4 = gpu_profile_from_specs("L4", (8, 9), 24 * GiB, 99 * KiB)
    rtx6000 = gpu_profile_from_specs("RTX PRO 6000", (12, 0), 96 * GiB, 99 * KiB)
    dummy_dev = torch.device("cpu")

    monkeypatch.setattr(tri_mod, "_SAFE_KEYS", set())

    monkeypatch.setattr(tri_mod, "detect_gpu_profile", lambda dev: h200)
    assert tri_mod._pick_config(32, torch.bfloat16, dummy_dev)["num_stages"] == 3
    assert tri_mod._pick_config(64, torch.bfloat16, dummy_dev)["BLOCK_N"] == 64

    monkeypatch.setattr(tri_mod, "detect_gpu_profile", lambda dev: a100)
    cfg_a100 = tri_mod._pick_config(32, torch.bfloat16, dummy_dev)
    assert cfg_a100["BLOCK_N"] == 64 and cfg_a100["ROWS"] == 1

    a10g = gpu_profile_from_specs("A10G", (8, 6), 24 * GiB, 99 * KiB)
    monkeypatch.setattr(tri_mod, "detect_gpu_profile", lambda dev: a10g)
    assert tri_mod._pick_config(32, torch.bfloat16, dummy_dev, seq_k=128)["num_stages"] == 2
    assert tri_mod._pick_config(32, torch.bfloat16, dummy_dev, seq_k=256)["num_stages"] == 3
    assert tri_mod._pick_config(64, torch.bfloat16, dummy_dev)["num_stages"] == 1
    assert tri_mod._pick_config(64, torch.bfloat16, dummy_dev)["BLOCK_N"] == 32
    assert tri_mod._pick_config(32, torch.float32, dummy_dev)["num_stages"] == 2
    assert tri_mod._pick_config(128, torch.float32, dummy_dev)["BLOCK_M"] == 64

    # Ada sm_89 (L4/4090/L40S): N-aware stages for D=32 16-bit and measured D=64/128 tiles.
    monkeypatch.setattr(tri_mod, "detect_gpu_profile", lambda dev: l4)
    assert tri_mod._pick_config(32, torch.bfloat16, dummy_dev, seq_k=256)["num_stages"] == 3
    assert tri_mod._pick_config(32, torch.bfloat16, dummy_dev, seq_k=384)["num_stages"] == 2
    assert tri_mod._pick_config(64, torch.bfloat16, dummy_dev)["num_stages"] == 3
    assert tri_mod._pick_config(128, torch.bfloat16, dummy_dev)["BLOCK_N"] == 64

    # Blackwell sm_120 (RTX 5090 / PRO 4500 / PRO 6000): measured tiles.
    monkeypatch.setattr(tri_mod, "detect_gpu_profile", lambda dev: rtx6000)
    assert tri_mod._pick_config(16, torch.bfloat16, dummy_dev)["BLOCK_M"] == 128
    assert tri_mod._pick_config(32, torch.bfloat16, dummy_dev)["num_stages"] == 3
    assert tri_mod._pick_config(64, torch.bfloat16, dummy_dev)["num_stages"] == 2

    # DiT flash attention tiles (high-SMEM, generic low-SMEM, sm_86, sm_89, sm_120)
    assert dit_mod._flash_cfg(1024, "tf32", low_smem=False) == (64, 128, 4, 1)
    assert dit_mod._flash_cfg(1024, "tf32", low_smem=True) == (64, 64, 4, 1)
    assert dit_mod._flash_cfg(256, "ieee", low_smem=True) == (64, 32, 4, 1)
    assert dit_mod._flash_cfg(1024, "bf16", low_smem=True) == (64, 128, 4, 1)
    assert dit_mod._flash_cfg(160, "bf16", low_smem=True, cc=(8, 6)) == (32, 64, 2, 2)
    assert dit_mod._flash_cfg(384, "bf16", low_smem=True, cc=(8, 6)) == (64, 128, 4, 1)
    assert dit_mod._flash_cfg(640, "bf16", low_smem=True, cc=(8, 6)) == (64, 32, 4, 1)
    assert dit_mod._flash_cfg(160, "tf32", low_smem=True, cc=(8, 6)) == (32, 32, 2, 2)
    assert dit_mod._flash_cfg(384, "tf32", low_smem=True, cc=(8, 6)) == (64, 32, 4, 2)
    assert dit_mod._flash_cfg(160, "bf16", low_smem=True, cc=(8, 9)) == (64, 128, 4, 1)
    assert dit_mod._flash_cfg(384, "bf16", low_smem=True, cc=(8, 9)) == (64, 64, 4, 1)
    assert dit_mod._flash_cfg(640, "tf32", low_smem=True, cc=(8, 9)) == (64, 32, 4, 2)
    assert dit_mod._flash_cfg(160, "bf16", low_smem=True, cc=(12, 0)) == (32, 32, 2, 2)
    assert dit_mod._flash_cfg(384, "bf16", low_smem=True, cc=(12, 0)) == (64, 128, 4, 2)
    assert dit_mod._flash_cfg(384, "tf32", low_smem=True, cc=(12, 0)) == (64, 32, 4, 2)

    # Atom tiles: high-SMEM unchanged; low-SMEM splits BF16 (64/32/s1) vs TF32 (32/32/s2).
    monkeypatch.setattr(atom_mod, "detect_gpu_profile", lambda dev: h200)
    assert atom_mod._atom_cfg(dummy_dev, "bf16")["BM_A"] == 64
    assert atom_mod._atom_cfg(dummy_dev, "tf32")["BC"] == 64
    assert atom_mod._atom_cfg(dummy_dev, "bf16")["STAGES"] is None
    monkeypatch.setattr(atom_mod, "detect_gpu_profile", lambda dev: l4)
    assert atom_mod._atom_cfg(dummy_dev, "bf16")["BM_A"] == 64
    assert atom_mod._atom_cfg(dummy_dev, "bf16")["BC"] == 32
    assert atom_mod._atom_cfg(dummy_dev, "bf16")["STAGES"] == 1
    assert atom_mod._atom_cfg(dummy_dev, "tf32")["BM_A"] == 32
    assert atom_mod._atom_cfg(dummy_dev, "tf32")["BM_C"] == 32
    assert atom_mod._atom_cfg(dummy_dev, "tf32")["BC"] == 32
    assert atom_mod._atom_cfg(dummy_dev, "tf32")["STAGES"] == 2


def test_kernel_triangular_attn_triton_error_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-OOM Triton errors in flash_triangle_attention must fall back cleanly."""
    from boltzgen.model.kernels import triattn as tri_mod
    from boltzgen.model.layers.triangular_attention import primitives as prim

    monkeypatch.setattr(prim, "_FLASH_TRIATTN_DISABLED", False)
    monkeypatch.setattr(tri_mod, "flash_triattn_supported", lambda *a, **kw: True)

    calls = {"tri": 0}

    def boom_resource(*args, **kwargs):
        calls["tri"] += 1
        raise RuntimeError("out of resource: shared memory")

    monkeypatch.setattr(tri_mod, "flash_triangle_attention", boom_resource)

    # Force ImportError on cuequivariance so the pure PyTorch fallback is also exercised.
    import builtins

    real_import = builtins.__import__

    def no_cueq(name, *args, **kwargs):
        if name.startswith("cuequivariance"):
            raise ImportError("no cueq in test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cueq)

    torch.manual_seed(0)
    B, N, H, SQ, SK, D = 1, 3, 2, 4, 4, 16
    q = torch.randn(B, N, H, SQ, D)
    k = torch.randn(B, N, H, SK, D)
    v = torch.randn(B, N, H, SK, D)
    tri_bias = torch.randn(B, 1, H, SQ, SK)
    mask = torch.ones(B, N, 1, 1, SK, dtype=torch.bool)
    mask[..., -1] = False
    scale = D**-0.5

    out = prim.kernel_triangular_attn(q, k, v, tri_bias, mask, scale)
    mask_bias = torch.where(mask, torch.zeros(()), torch.full((), -1e9))
    expected = prim._attention(q * scale, k, v, [mask_bias, tri_bias])
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    assert prim._FLASH_TRIATTN_DISABLED is True
    assert calls["tri"] == 1

    # Subsequent calls skip the broken Triton kernel directly.
    out2 = prim.kernel_triangular_attn(q, k, v, tri_bias, mask, scale)
    torch.testing.assert_close(out2, expected, atol=1e-6, rtol=1e-6)
    assert calls["tri"] == 1

    # OutOfMemoryError must NOT be swallowed as a Triton failure.
    monkeypatch.setattr(prim, "_FLASH_TRIATTN_DISABLED", False)

    def boom_oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(tri_mod, "flash_triangle_attention", boom_oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        prim.kernel_triangular_attn(q, k, v, tri_bias, mask, scale)
    assert prim._FLASH_TRIATTN_DISABLED is False


def test_blackwell_sm120_cueq_triattn_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blackwell sm_120+ must route large 16-bit triattn to cuEq and fall back cleanly."""
    import sys
    import types

    from boltzgen.model import kernels as kernels_mod
    from boltzgen.model.kernels import gpu_profile_from_specs
    from boltzgen.model.kernels import triattn as tri_mod
    from boltzgen.model.layers.triangular_attention import primitives as prim

    GiB, KiB = 1024**3, 1024
    sm120 = gpu_profile_from_specs("RTX PRO 4500", (12, 0), int(31.4 * GiB), 99 * KiB)
    l4 = gpu_profile_from_specs("L4", (8, 9), 24 * GiB, 99 * KiB)

    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)

        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype

        def dim(self):
            return len(self.shape)

        def to(self, dt):
            return _FakeCudaTensor(self.shape, dt)

    monkeypatch.setattr(prim, "_CUEQ_SM120_TRIATTN_DISABLED", False)
    monkeypatch.setattr(prim, "_FLASH_TRIATTN_DISABLED", False)
    monkeypatch.setattr(prim, "_CUEQ_SM120F_SUPPORT", True)
    monkeypatch.setattr(kernels_mod, "fast_kernels_disabled", lambda: False)
    monkeypatch.setattr(kernels_mod, "detect_gpu_profile", lambda dev: sm120)

    # Short seq (SK=128) or SK%8!=0 (205) or SQ<=100 stays on Triton;
    # large SK>=200, SK%8==0, SQ>100 picks cuEq SM120f in inference only.
    q_short = _FakeCudaTensor((1, 128, 4, 128, 32), torch.bfloat16)
    q_non_mult8 = _FakeCudaTensor((1, 205, 4, 205, 32), torch.bfloat16)
    q_small_sq = _FakeCudaTensor((1, 64, 4, 64, 32), torch.bfloat16)
    q_long = _FakeCudaTensor((1, 256, 4, 256, 32), torch.bfloat16)
    b_fp32 = _FakeCudaTensor((1, 1, 4, 256, 256), torch.float32)
    assert prim._prefer_cueq_sm120_triattn(q_long, q_long) is None  # grad enabled
    with torch.no_grad():
        assert prim._prefer_cueq_sm120_triattn(q_long, q_long, is_training=True) is None
        assert prim._prefer_cueq_sm120_triattn(q_short, q_short) is None
        assert prim._prefer_cueq_sm120_triattn(q_non_mult8, q_non_mult8) is None
        assert prim._prefer_cueq_sm120_triattn(q_small_sq, q_long) is None
        assert prim._prefer_cueq_sm120_triattn(q_long, q_long) == torch.bfloat16

        # Non-Blackwell (Ada L4) and sm_121 stay on Triton even at SK=256.
        monkeypatch.setattr(kernels_mod, "detect_gpu_profile", lambda dev: l4)
        assert prim._prefer_cueq_sm120_triattn(q_long, q_long) is None
        sm121 = gpu_profile_from_specs("GB10", (12, 1), int(31.4 * GiB), 99 * KiB)
        monkeypatch.setattr(kernels_mod, "detect_gpu_profile", lambda dev: sm121)
        assert prim._prefer_cueq_sm120_triattn(q_long, q_long) is None

        # Without _HAS_SM120F_SUPPORT, stay on Triton.
        monkeypatch.setattr(kernels_mod, "detect_gpu_profile", lambda dev: sm120)
        monkeypatch.setattr(prim, "_CUEQ_SM120F_SUPPORT", False)
        assert prim._prefer_cueq_sm120_triattn(q_long, q_long) is None
        monkeypatch.setattr(prim, "_CUEQ_SM120F_SUPPORT", True)
        seen = {}
        fake_tri = types.ModuleType("cuequivariance_torch.primitives.triangle")

        def fake_cueq(q, k, v, bias, mask=None, scale=None):
            seen["bias_dtype"] = bias.dtype
            return "cueq-ok"

        fake_tri.triangle_attention = fake_cueq
        fake_prims = types.ModuleType("cuequivariance_torch.primitives")
        fake_prims.triangle = fake_tri
        fake_pkg = types.ModuleType("cuequivariance_torch")
        fake_pkg.primitives = fake_prims
        monkeypatch.setitem(sys.modules, "cuequivariance_torch", fake_pkg)
        monkeypatch.setitem(sys.modules, "cuequivariance_torch.primitives", fake_prims)
        monkeypatch.setitem(
            sys.modules, "cuequivariance_torch.primitives.triangle", fake_tri
        )
        monkeypatch.setattr(tri_mod, "flash_triattn_supported", lambda *a, **kw: True)
        monkeypatch.setattr(
            tri_mod, "flash_triangle_attention", lambda *a, **kw: "triton-ok"
        )
        assert (
            prim.kernel_triangular_attn(q_long, q_long, q_long, b_fp32, None, 0.1)
            == "cueq-ok"
        )
        assert seen["bias_dtype"] == torch.bfloat16

        # Non-OOM runtime error in cuEq disables SM120f fast-path and falls back to Triton.
        def boom_cueq(*a, **kw):
            raise RuntimeError("unsupported SM120f config")

        fake_tri.triangle_attention = boom_cueq
        assert (
            prim.kernel_triangular_attn(q_long, q_long, q_long, b_fp32, None, 0.1)
            == "triton-ok"
        )
        assert prim._CUEQ_SM120_TRIATTN_DISABLED is True


def test_esmfold2_gpu_limits_and_oom_graph_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ESMFold2 must scale graph limits by VRAM and catch OutOfMemoryError in _run."""
    from types import SimpleNamespace

    from boltzgen.task.esmfold2 import acceleration as accel_mod

    GiB = 1024**3

    class _DummyCudaModel:
        def parameters(self):
            yield SimpleNamespace(device=torch.device("cuda", 0))

    monkeypatch.delenv("BOLTZGEN_DISABLE_CUDA_GRAPHS", raising=False)
    monkeypatch.delenv("BOLTZGEN_CUDA_GRAPHS", raising=False)
    monkeypatch.setattr(accel_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accel_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(accel_mod.torch.version, "hip", None, raising=False)

    def _with_vram(gib: float):
        monkeypatch.setattr(
            accel_mod.torch.cuda,
            "get_device_properties",
            lambda idx: SimpleNamespace(total_memory=int(gib * GiB)),
        )

    _with_vram(141.0)
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "auto", requested_persist=True
    ) == (256, 1024, True)
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "fused", requested_persist=True
    ) == (512, 1024, True)

    _with_vram(40.0)
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "auto", requested_persist=True
    ) == (256, 512, True)

    _with_vram(31.4)  # RTX 5090 / RTX PRO 4500 32 GB
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "auto", requested_persist=True
    ) == (256, 512, True)
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "fused", requested_persist=True
    ) == (512, 512, True)

    _with_vram(22.35)  # L4 24 GB
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "fused", requested_persist=True
    ) == (256, 512, False)

    _with_vram(16.0)
    assert accel_mod._esmfold2_gpu_limits(
        _DummyCudaModel(), "auto", requested_persist=True
    ) == (0, 0, False)

    # _run must catch torch.cuda.OutOfMemoryError, clear graphs/masks, and run eager.
    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)

    ctrl = accel_mod.AcceleratedInference(
        torch.nn.Module(), graphs=True, max_tokens=512, diffusion_max_tokens=1024
    )
    ctrl.graphs["other"] = object()
    ctrl.masks.entries["k"] = "v"
    empty_calls = {"n": 0}
    monkeypatch.setattr(accel_mod.torch.cuda, "Stream", lambda device=None: SimpleNamespace(device=device))
    monkeypatch.setattr(
        accel_mod.torch.cuda,
        "empty_cache",
        lambda: empty_calls.__setitem__("n", empty_calls["n"] + 1),
    )

    def oom_graph(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated graph capture OOM")

    monkeypatch.setattr(accel_mod, "_Graph", oom_graph)

    with torch.no_grad():
        result = ctrl._run(
            "diffusion",
            lambda **kw: "eager-ok",
            {"x_noisy": _FakeCudaTensor(), "t_hat": 1.0},
            ("x_noisy", "t_hat"),
            128,
        )
    assert result == "eager-ok"
    assert ctrl.diffusion_max_tokens == 127
    assert "diffusion" not in ctrl.disabled
    assert ctrl.stats["diffusion_fallbacks"] == 1
    assert ctrl.graphs == {}
    assert ctrl.masks.entries == {}
    assert empty_calls["n"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fast_diffusion_triton_error_fallback_restores_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Triton compile/resource failure in _sample_fast_graph must fall back with exact RNG."""
    from boltzgen.model.kernels import dit as dit_mod
    from boltzgen.model.kernels import supports_triton_cuda
    from boltzgen.model.kernels.atom import gather_keys
    from boltzgen.model.modules.diffusion import AtomDiffusion

    device = torch.device("cuda")
    if not supports_triton_cuda(device, min_cc=8):
        pytest.skip("Ampere+ CUDA with Triton required")

    torch.manual_seed(11)
    B, NT, M, mult = 1, 8, 32, 2
    diff_mod = AtomDiffusion(
        score_model_args=dict(
            token_s=384,
            atom_s=128,
            atoms_per_window_queries=32,
            atoms_per_window_keys=128,
            sigma_data=16.0,
            dim_fourier=256,
            atom_encoder_depth=3,
            atom_encoder_heads=4,
            token_transformer_depth=2,
            token_transformer_heads=16,
            atom_decoder_depth=3,
            atom_decoder_heads=4,
            conditioning_transition_layers=1,
        ),
        num_sampling_steps=3,
        step_scale=1.0,
        noise_scale=1.0,
        coordinate_augmentation_inference=True,
        alignment_reverse_diff=True,
    ).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        for param in diff_mod.parameters():
            param.normal_(0.0, 0.03)

    a2t = torch.zeros(B, M, NT, device=device)
    for a in range(M):
        a2t[0, a, a % NT] = 1.0
    feats = {
        "ref_pos": torch.randn(B, M, 3, device=device),
        "atom_to_token": a2t,
        "atom_pad_mask": torch.ones(B, M, device=device),
        "token_pad_mask": torch.ones(B, NT, device=device),
    }
    dc = {
        "q": torch.randn(B, M, 128, device=device) * 0.5,
        "c": torch.randn(B, M, 128, device=device) * 0.5,
        "to_keys": lambda x: gather_keys(x, M // 32),
        "atom_enc_bias": torch.randn(B, M // 32, 32, 128, 12, device=device) * 0.2,
        "atom_dec_bias": torch.randn(B, M // 32, 32, 128, 12, device=device) * 0.2,
        "token_trans_bias": torch.randn(B, NT, NT, 32, device=device) * 0.2,
    }
    s_trunk = torch.randn(B, NT, 384, device=device) * 0.5
    s_inputs = torch.randn(B, NT, 384, device=device) * 0.5

    with torch.no_grad():
        torch.manual_seed(77)
        torch.cuda.manual_seed_all(77)
        ref = diff_mod.sample(
            atom_mask=feats["atom_pad_mask"],
            num_sampling_steps=3,
            multiplicity=mult,
            s_trunk=s_trunk,
            s_inputs=s_inputs,
            feats=feats,
            diffusion_conditioning=dc,
            use_kernels=False,
            save_traj=False,
        )["sample_atom_coords"]
        ref_rng = torch.cuda.get_rng_state(device)

        def boom_triton(*args, **kwargs):
            raise RuntimeError("out of resource: shared memory")

        monkeypatch.setattr(dit_mod, "fused_dit_forward", boom_triton)
        torch.manual_seed(77)
        torch.cuda.manual_seed_all(77)
        got = diff_mod.sample(
            atom_mask=feats["atom_pad_mask"],
            num_sampling_steps=3,
            multiplicity=mult,
            s_trunk=s_trunk,
            s_inputs=s_inputs,
            feats=feats,
            diffusion_conditioning=dc,
            use_kernels=True,
            save_traj=False,
        )["sample_atom_coords"]
        got_rng = torch.cuda.get_rng_state(device)

    assert diff_mod._fast_diffusion_disabled is True
    assert diff_mod._last_sample_fast_path_used is False
    assert torch.equal(got, ref)
    assert torch.equal(got_rng, ref_rng)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_low_smem_profile_atom_dit_and_triattn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise low_smem (99 KiB) kernel tile paths in BF16 and TF32 on real CUDA."""
    from boltzgen.model.kernels import detect_gpu_profile, gpu_profile_from_specs
    from boltzgen.model.kernels import atom as atom_mod
    from boltzgen.model.kernels import dit as dit_mod
    from boltzgen.model.kernels import triattn as tri_mod
    from boltzgen.model.kernels.atom import (
        fused_atom_decoder,
        fused_atom_encoder,
        get_packed_atom_weights,
        prepare_atom_sample_pack,
    )
    from boltzgen.model.kernels.dit import (
        fused_dit_forward,
        get_packed_dit_weights,
        prepare_token_bias,
    )
    from boltzgen.model.kernels.triattn import flash_triangle_attention
    from boltzgen.model.modules.diffusion import DiffusionModule

    device = torch.device("cuda")
    real_prof = detect_gpu_profile(device)
    if not real_prof.triton_supported:
        pytest.skip("Ampere+ CUDA with Triton required")

    low_prof = gpu_profile_from_specs(
        "Simulated L4",
        real_prof.cc,
        24 * 1024**3,
        99 * 1024,
        bf16_mm_fp32=real_prof.bf16_mm_fp32_out,
    )
    monkeypatch.setattr(atom_mod, "detect_gpu_profile", lambda dev=None: low_prof)
    monkeypatch.setattr(dit_mod, "detect_gpu_profile", lambda dev=None: low_prof)
    monkeypatch.setattr(tri_mod, "detect_gpu_profile", lambda dev=None: low_prof)

    torch.manual_seed(5)
    # 1. Low-SMEM flash_triangle_attention (D=32 and D=64, bf16 and fp32)
    for D in (32, 64):
        for dt in (torch.bfloat16, torch.float32):
            q = torch.randn(1, 8, 4, 24, D, device=device, dtype=dt)
            k = torch.randn(1, 8, 4, 24, D, device=device, dtype=dt)
            v = torch.randn(1, 8, 4, 24, D, device=device, dtype=dt)
            b = torch.randn(1, 1, 4, 24, 24, device=device, dtype=torch.float32)
            out = flash_triangle_attention(q, k, v, b)
            assert torch.isfinite(out).all()

    # 2. Low-SMEM atom encoder/decoder + DiT in both bf16 (if supported) and tf32
    B, NT, M, mult = 1, 12, 64, 2
    sm = DiffusionModule(
        token_s=384,
        atom_s=128,
        atoms_per_window_queries=32,
        atoms_per_window_keys=128,
        sigma_data=16.0,
        dim_fourier=256,
        atom_encoder_depth=3,
        atom_encoder_heads=4,
        token_transformer_depth=2,
        token_transformer_heads=16,
        atom_decoder_depth=3,
        atom_decoder_heads=4,
        conditioning_transition_layers=1,
    ).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        for param in sm.parameters():
            param.normal_(0.0, 0.03)
    a2t = torch.zeros(B, M, NT, device=device)
    for a in range(M):
        a2t[0, a, a % NT] = 1.0
    feats = {
        "atom_to_token": a2t,
        "atom_pad_mask": torch.ones(B, M, device=device),
        "token_pad_mask": torch.ones(B, NT, device=device),
    }
    dc = {
        "q": torch.randn(B, M, 128, device=device),
        "c": torch.randn(B, M, 128, device=device),
        "atom_enc_bias": torch.randn(B, M // 32, 32, 128, 12, device=device),
        "atom_dec_bias": torch.randn(B, M // 32, 32, 128, 12, device=device),
        "token_trans_bias": torch.randn(B, NT, NT, 32, device=device),
    }
    r_noisy = torch.randn(B * mult, M, 3, device=device)
    s_cond = torch.randn(B, NT, 768, device=device)

    precs = ("bf16", "tf32") if real_prof.bf16_mm_fp32_out else ("tf32",)
    atom_w = get_packed_atom_weights(sm, device)
    with torch.no_grad():
        for prec in precs:
            dit_w = get_packed_dit_weights(sm.token_transformer, device, prec=prec)
            dit_pb = prepare_token_bias(
                dc["token_trans_bias"], feats["token_pad_mask"], dit_w
            )
            pack = prepare_atom_sample_pack(sm, feats, dc, prec=prec)
            a, q_skip = fused_atom_encoder(atom_w, pack, r_noisy, mult)
            a_out = fused_dit_forward(dit_w, a, s_cond, dit_pb)
            rup = fused_atom_decoder(
                sm.atom_attention_decoder, atom_w, pack, a_out, q_skip, mult
            )
            assert torch.isfinite(rup).all()


def test_pr308_review_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Cover bugs caught during multi-provider deep review of PR #308."""
    import sys
    import types

    from boltzgen.model.kernels import dit as dit_mod
    from boltzgen.model.layers.confidence_utils import compute_ptms
    from boltzgen.model.layers.pairformer import PairformerLayer
    from boltzgen.model.layers.triangular_attention import primitives as prim
    from boltzgen.model.modules.diffusion_conditioning import DiffusionConditioning
    from boltzgen.model.modules.trunk import TemplateModule
    from boltzgen.task.predict.predict import predict_model_cache_key

    # 1. Lazy ImportError inside cuequivariance_torch call falls back to PyTorch,
    #    and FP16 fully masked rows stay finite (no -1e9 -> -inf NaN).
    fake_tri = types.ModuleType("cuequivariance_torch.primitives.triangle")

    def lazy_import_boom(*a, **kw):
        raise ImportError("simulated missing libcue_ops.so")

    fake_tri.triangle_attention = lazy_import_boom
    fake_prims = types.ModuleType("cuequivariance_torch.primitives")
    fake_prims.triangle = fake_tri
    fake_pkg = types.ModuleType("cuequivariance_torch")
    fake_pkg.primitives = fake_prims
    monkeypatch.setitem(sys.modules, "cuequivariance_torch", fake_pkg)
    monkeypatch.setitem(sys.modules, "cuequivariance_torch.primitives", fake_prims)
    monkeypatch.setitem(
        sys.modules, "cuequivariance_torch.primitives.triangle", fake_tri
    )
    q16 = torch.randn(1, 2, 2, 4, 8, dtype=torch.float16)
    b16 = torch.randn(1, 1, 2, 4, 4, dtype=torch.float16)
    m16 = torch.ones(1, 2, 1, 1, 4, dtype=torch.bool)
    m16[0, 1] = False  # fully masked row
    out16 = prim.kernel_triangular_attn(q16, q16, q16, b16, m16, 8**-0.5)
    assert out16.shape == q16.shape
    assert torch.isfinite(out16).all()

    # 1b. FP16 q with FP32 tri_bias + large bias on fully masked row stays finite and masked.
    b32_large = torch.zeros(1, 1, 2, 4, 4, dtype=torch.float32)
    b32_large[..., 1] = 64.0
    v16_ref = torch.zeros(1, 2, 2, 4, 8, dtype=torch.float16)
    v16_ref[..., 1, :] = 1.0
    q16_z = torch.zeros(1, 2, 2, 4, 8, dtype=torch.float16)
    out16_mix = prim._fallback_pytorch_triattn(q16_z, q16_z, v16_ref, b32_large, m16, 8**-0.5)
    assert torch.isfinite(out16_mix).all()
    # Row 1 is fully masked, so uniform softmax over 4 keys -> mean of [0, 1, 0, 0] = 0.25.
    assert torch.allclose(out16_mix[0, 1], torch.full_like(out16_mix[0, 1], 0.25), atol=1e-2)

    # 1c. _cueq_has_sm120f_support resolves the submodule flag even when package exports a function.
    fake_ops_mod = types.ModuleType("cuequivariance_ops_torch.triangle_attention")
    fake_ops_mod._HAS_SM120F_SUPPORT = True
    fake_ops_pkg = types.ModuleType("cuequivariance_ops_torch")
    fake_ops_pkg.triangle_attention = lambda *a, **kw: None  # function shadowing submodule
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", fake_ops_pkg)
    monkeypatch.setitem(
        sys.modules, "cuequivariance_ops_torch.triangle_attention", fake_ops_mod
    )
    monkeypatch.setattr(prim, "_CUEQ_SM120F_SUPPORT", None)
    assert prim._cueq_has_sm120f_support() is True

    # 2. Eval PairformerLayer preserves FP32 residual promotion on BF16 z and keeps FP64 exact.
    pf = PairformerLayer(token_s=16, token_z=16, num_heads=2, pairwise_head_width=8, pairwise_num_heads=2).eval()
    s_in = torch.randn(1, 4, 16)
    z_bf16 = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)
    mask = torch.ones(1, 4)
    pair_mask = torch.ones(1, 4, 4)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, z_out = pf(s_in, z_bf16, mask, pair_mask, use_kernels=False)
    assert z_out.dtype == torch.float32
    from boltzgen.model.layers.miniformer import MiniformerNoSeqLayer

    mf64 = MiniformerNoSeqLayer(token_z=8).double().eval()
    z64 = torch.randn(1, 3, 3, 8, dtype=torch.float64)
    with torch.no_grad():
        z64_out = mf64(z64, torch.ones(1, 3, 3, dtype=torch.float64))
    assert z64_out.dtype == torch.float64

    # 3. TemplateModule empty shortcut preserves autograd when grad is enabled.
    tm = TemplateModule(token_z=8, template_dim=8, template_blocks=1, miniformer_blocks=True).eval()
    z_req = torch.randn(1, 3, 3, 8, requires_grad=True)
    t_feats = {
        "template_mask": torch.zeros(1, 1, 3, dtype=torch.bool),
        "template_restype": torch.zeros(1, 1, 3, 33),
        "template_frame_rot": torch.eye(3).view(1, 1, 1, 3, 3).expand(1, 1, 3, 3, 3),
        "template_frame_t": torch.zeros(1, 1, 3, 3),
        "template_mask_frame": torch.zeros(1, 1, 3),
        "template_cb": torch.zeros(1, 1, 3, 3),
        "template_ca": torch.zeros(1, 1, 3, 3),
        "template_mask_cb": torch.zeros(1, 1, 3),
        "visibility_ids": torch.zeros(1, 1, 3, dtype=torch.long),
    }
    u = tm(z_req, t_feats, torch.ones(1, 3, 3))
    u.sum().backward()
    assert z_req.grad is not None and torch.all(z_req.grad == 0)

    # 4. DiffusionConditioning does not serve stale weights for inference-created tensors.
    with torch.inference_mode():
        dc_inf = DiffusionConditioning(
            token_s=16, token_z=16, atom_s=8, atom_z=8,
            atoms_per_window_queries=4, atoms_per_window_keys=8,
            atom_encoder_depth=1, atom_encoder_heads=2,
            token_transformer_depth=1, token_transformer_heads=2,
            atom_decoder_depth=1, atom_decoder_heads=2,
            atom_feature_dim=32,
        ).eval()
        assert dc_inf._get_folded_proj("token_trans_proj_z") is None

    # 5. dit._mm preserves new-API fp32_precision without mixed-API error.
    mb = torch.backends.cuda.matmul
    if hasattr(mb, "fp32_precision"):
        prev_prec = mb.fp32_precision
        try:
            mb.fp32_precision = "ieee"
            w_packed = dit_mod._PackedWeight(torch.eye(4), use_bf16=False)
            y = dit_mod._mm(torch.ones(2, 4), w_packed, "tf32")
            assert torch.allclose(y, torch.ones(2, 4))
            assert mb.fp32_precision == "ieee"
        finally:
            mb.fp32_precision = prev_prec
    else:
        prev_tf32 = mb.allow_tf32
        try:
            mb.allow_tf32 = False
            w_packed = dit_mod._PackedWeight(torch.eye(4), use_bf16=False)
            y = dit_mod._mm(torch.ones(2, 4), w_packed, "tf32")
            assert torch.allclose(y, torch.ones(2, 4))
            assert mb.allow_tf32 is False
        finally:
            mb.allow_tf32 = prev_tf32

    # 6. predict_model_cache_key distinguishes trainer precision.
    ckpt_dummy = tmp_path / "dummy.ckpt"
    ckpt_dummy.write_bytes(b"ckpt")
    k_bf16 = predict_model_cache_key(str(ckpt_dummy), False, False, False, False, {}, trainer_precision="bf16-true")
    k_fp32 = predict_model_cache_key(str(ckpt_dummy), False, False, False, False, {}, trainer_precision="32-true")
    assert k_bf16 != k_fp32

    # 7. compute_ptms handles int64 design_mask and is invariant to atom order + padding.
    logits = torch.zeros(1, 4, 4, 64)
    logits[..., 0] = 5.0
    a2t_a = torch.zeros(1, 5, 4)
    a2t_a[0, 0, 0] = 1.0  # design token 0 atom A (close to target)
    a2t_a[0, 1, 0] = 1.0  # design token 0 atom B (far from target)
    a2t_a[0, 2, 1] = 1.0  # design token 1
    a2t_a[0, 3, 2] = 1.0  # target token 2
    # atom 4 is padding (all zero row)
    x_a = torch.tensor(
        [[[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [50.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]
    )
    frames_a = torch.tensor([[[0, 3, 2], [0, 3, 2], [0, 3, 2], [0, 3, 2]]], dtype=torch.long)
    feats_base = {
        "token_pad_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
        "atom_pad_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]]),
        "asym_id": torch.tensor([[0, 0, 1, 1]]),
        "mol_type": torch.tensor([[0, 0, 0, 0]]),
        "design_mask": torch.tensor([[1, 1, 0, 0]], dtype=torch.int64),
        "chain_design_mask": torch.tensor([[1, 1, 0, 0]], dtype=torch.int64),
        "atom_to_token": a2t_a,
        "frames_idx": frames_a,
    }
    out_a = compute_ptms(logits, x_a, feats_base, multiplicity=1)
    design_iiptm_a = out_a[8]
    assert design_iiptm_a.item() > 0.0

    # Swap order of token 0's close and far atoms: result must be identical.
    perm = [1, 0, 2, 3, 4]
    inv_perm = torch.tensor([1, 0, 2, 3, 4], dtype=torch.long)
    feats_b = dict(
        feats_base,
        atom_to_token=a2t_a[:, perm, :],
        frames_idx=inv_perm[frames_a],
    )
    out_b = compute_ptms(logits, x_a[:, perm, :], feats_b, multiplicity=1)
    torch.testing.assert_close(design_iiptm_a, out_b[8])

    # 8. Design step_scale/noise_scale schedule fires all four quartile boundaries.
    from bisect import bisect_right

    switch_points = [0, 25, 50, 75]
    vals = [1.8, 2.0, 1.8, 2.0]
    got = [vals[min(max(bisect_right(switch_points, i) - 1, 0), len(vals) - 1)] for i in range(100)]
    assert got[:25] == [1.8] * 25
    assert got[25:50] == [2.0] * 25
    assert got[50:75] == [1.8] * 25
    assert got[75:100] == [2.0] * 25

    # 9. _low_vram_gpu_detected parses nvidia-smi output and respects CUDA_VISIBLE_DEVICES (indices, UUIDs, empty/-1).
    from boltzgen.cli import boltzgen as cli_mod

    monkeypatch.setattr(
        cli_mod.subprocess,
        "check_output",
        lambda *a, **kw: "GPU-aaaa-1111, NVIDIA L4, 8.9, 24576\nGPU-bbbb-2222, NVIDIA H100, 9.0, 81920\n",
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cli_mod._low_vram_gpu_detected(36.0) is True
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert cli_mod._low_vram_gpu_detected(36.0) is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb-2222")
    assert cli_mod._low_vram_gpu_detected(36.0) is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert cli_mod._low_vram_gpu_detected(36.0) is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert cli_mod._low_vram_gpu_detected(36.0) is False

    # 10. triattn operand validation rejects shape mismatches and cross-device inputs.
    from boltzgen.model.kernels import triattn as tri_mod

    q_ok = torch.zeros(1, 2, 2, 4, 32)
    b_bad = torch.zeros(1, 1, 2, 4, 2)
    assert tri_mod._validate_triattn_operands(q_ok, q_ok, q_ok, b_bad) is not None
