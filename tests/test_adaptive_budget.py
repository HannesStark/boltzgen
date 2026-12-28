"""Tests for two-stage adaptive sampling budget selection and pipeline orchestration."""

# ruff: noqa: INP001, PLR2004

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from statistics import NormalDist
from typing import Any

import numpy as np
import omegaconf
import pandas as pd
import pytest
import yaml

from boltzgen.cli import adaptive_budget as ab
from boltzgen.cli import boltzgen as cli
from boltzgen.task.esmfold2.contract import (
    ESM_VERSION,
    ESMC_REVISION,
    MODEL_REVISION,
    SCORE_DIR,
    SCORE_KEY,
    file_sha256,
    fingerprint,
)
from boltzgen.task.predict.data_from_yaml import _completed_sample_prefix
from boltzgen.task.task import Task


# ---------------------------------------------------------------------------
# Unit tests: statistical estimator and stem matching
# ---------------------------------------------------------------------------


def test_wilson_lower_bound_exact_and_monotonic() -> None:
    assert ab.wilson_lower_bound(0.0, 500, 0.95) == 0.0
    assert ab.wilson_lower_bound(0.0, 1000, 0.5) == 0.0
    assert ab.wilson_lower_bound(0.25, 1000, 0.5) == pytest.approx(0.25)
    assert ab.wilson_lower_bound(1.0, 1000, 0.5) == 1.0

    # Closed-form check for k=50, n=1000, one-sided 95% Wilson lower bound
    p = 0.05
    n = 1000.0
    z = NormalDist().inv_cdf(0.95)
    denom = 1.0 + z * z / n
    expected = (p + z * z / (2 * n) - z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    assert ab.wilson_lower_bound(p, n, 0.95) == pytest.approx(expected, rel=1e-12, abs=1e-15)

    # Strict monotonicity in confidence, pass_rate, and trials
    assert ab.wilson_lower_bound(0.2, 500, 0.99) < ab.wilson_lower_bound(0.2, 500, 0.95)
    assert ab.wilson_lower_bound(0.2, 500, 0.95) < ab.wilson_lower_bound(0.2, 500, 0.5)
    assert ab.wilson_lower_bound(0.1, 500, 0.95) < ab.wilson_lower_bound(0.2, 500, 0.95)
    assert ab.wilson_lower_bound(0.2, 200, 0.95) < ab.wilson_lower_bound(0.2, 1000, 0.95)


@pytest.mark.parametrize(
    ("pass_rate", "trials", "confidence"),
    [
        (-0.01, 100, 0.95),
        (1.01, 100, 0.95),
        (float("nan"), 100, 0.95),
        (0.5, 0, 0.95),
        (0.5, -10, 0.95),
        (0.5, float("inf"), 0.95),
        (0.5, 100, 0.49),
        (0.5, 100, 0.0),
        (0.5, 100, 1.0),
        (0.5, 100, float("nan")),
    ],
)
def test_wilson_lower_bound_rejects_invalid_inputs(
    pass_rate: float, trials: float, confidence: float
) -> None:
    with pytest.raises(ValueError):
        ab.wilson_lower_bound(pass_rate, trials, confidence)


def test_estimate_target_budget_scales_with_pass_rate() -> None:
    settings = ab.AdaptiveBudgetSettings(
        pilot_designs=1000,
        target_passing_designs=1000,
        min_designs=1000,
        max_designs=60000,
        confidence=0.95,
    )
    easy = ab.estimate_target_budget(
        target="gm2a_mini",
        pilot_backbones=1000,
        analyzed_designs=1000,
        unique_designs=1000,
        passing_designs=700,
        settings=settings,
        diffusion_batch_size=10,
    )
    hard = ab.estimate_target_budget(
        target="hnmt_vhh",
        pilot_backbones=1000,
        analyzed_designs=1000,
        unique_designs=1000,
        passing_designs=50,
        settings=settings,
        diffusion_batch_size=10,
    )
    assert easy.selected_num_designs < 2000
    assert 20000 < hard.selected_num_designs < 30000
    assert not easy.capped_at_max
    assert not hard.capped_at_max


def test_estimate_target_budget_edge_cases() -> None:
    settings = ab.AdaptiveBudgetSettings(
        pilot_designs=500,
        target_passing_designs=1000,
        min_designs=500,
        max_designs=60000,
        confidence=0.95,
    )

    # Zero passing designs in pilot -> cleanly capped at max_designs
    zero = ab.estimate_target_budget(
        target="impossible",
        pilot_backbones=500,
        analyzed_designs=500,
        unique_designs=500,
        passing_designs=0,
        settings=settings,
        diffusion_batch_size=10,
    )
    assert zero.lower_pass_rate == 0.0
    assert zero.selected_num_designs == 60000
    assert zero.target_batches == 6000
    assert zero.capped_at_max is True

    # Already satisfied in pilot -> zero extra designs requested
    satisfied_settings = ab.AdaptiveBudgetSettings(
        pilot_designs=1000,
        target_passing_designs=500,
        min_designs=1000,
        max_designs=60000,
        confidence=0.95,
    )
    done = ab.estimate_target_budget(
        target="easy",
        pilot_backbones=1000,
        analyzed_designs=1000,
        unique_designs=1000,
        passing_designs=600,
        settings=satisfied_settings,
        diffusion_batch_size=10,
    )
    assert done.remaining_passing_needed == 0
    assert done.selected_num_designs == 1000
    assert done.target_batches == 100
    assert done.capped_at_max is False

    # min_designs floor above pilot_designs is honored even when satisfied
    floor_settings = ab.AdaptiveBudgetSettings(
        pilot_designs=500,
        target_passing_designs=200,
        min_designs=2000,
        max_designs=60000,
        confidence=0.95,
    )
    floored = ab.estimate_target_budget(
        target="floored",
        pilot_backbones=500,
        analyzed_designs=500,
        unique_designs=500,
        passing_designs=400,
        settings=floor_settings,
        diffusion_batch_size=10,
    )
    assert floored.remaining_passing_needed == 0
    assert floored.selected_num_designs == 2000

    # sequences_per_backbone > 1 uses backbone-level effective_trials and divides additional slots
    multi_seq = ab.estimate_target_budget(
        target="multiseq",
        pilot_backbones=500,
        analyzed_designs=1000,
        unique_designs=1000,
        passing_designs=100,
        settings=settings,
        diffusion_batch_size=10,
        sequences_per_backbone=2,
    )
    assert multi_seq.denominator_designs == 1000
    assert multi_seq.effective_trials == 500.0
    assert multi_seq.raw_pass_rate == pytest.approx(0.10)
    expected_lb = ab.wilson_lower_bound(0.10, 500.0, 0.95)
    assert multi_seq.lower_pass_rate == pytest.approx(expected_lb)
    expected_add_slots = math.ceil(900 / expected_lb)
    expected_total = 500 + math.ceil(expected_add_slots / 2)
    assert multi_seq.selected_num_designs == expected_total

    # Failed folds / duplicate sequences reduce effective yield via denominator_designs
    lossy = ab.estimate_target_budget(
        target="lossy",
        pilot_backbones=500,
        analyzed_designs=450,
        unique_designs=400,
        passing_designs=50,
        settings=ab.AdaptiveBudgetSettings(
            pilot_designs=500,
            target_passing_designs=100,
            min_designs=500,
            max_designs=60000,
            confidence=0.5,
        ),
        diffusion_batch_size=10,
    )
    assert lossy.denominator_designs == 500
    assert lossy.raw_pass_rate == pytest.approx(0.10)
    assert lossy.selected_num_designs == 1000


def test_infer_design_stem_handles_prefixes_and_multiplicity() -> None:
    stems = ["foo", "foo_bar", "foo_1_bar"]
    assert ab.infer_design_stem("foo", stems) == "foo"
    assert ab.infer_design_stem("foo_001", stems) == "foo"
    assert ab.infer_design_stem("foo_001_0", stems) == "foo"
    assert ab.infer_design_stem("foo_bar_042", stems) == "foo_bar"
    assert ab.infer_design_stem("foo_bar_042_3", stems) == "foo_bar"
    assert ab.infer_design_stem("foo_1_bar_000", stems) == "foo_1_bar"
    assert ab.infer_design_stem("foo_001_gen", stems) == "foo"
    assert ab.infer_design_stem("unrelated_001", stems) is None


# ---------------------------------------------------------------------------
# CLI argument validation & configure_command tests
# ---------------------------------------------------------------------------


def _parse_configure_args(tmp_path: Path, *extra: str):
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()
    return cli.build_parser().parse_args(
        [
            "configure",
            str(tmp_path / "target.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--protocol",
            "protein-small_molecule",
            "--design_checkpoints",
            str(ckpt),
            "--inverse_fold_checkpoint",
            str(ckpt),
            "--folding_checkpoint",
            str(ckpt),
            "--affinity_checkpoint",
            str(ckpt),
            "--devices",
            "1",
            "--use_kernels",
            "false",
            *extra,
        ]
    )


def test_cli_validation_rejects_invalid_adaptive_combinations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)

    # Adaptive-only flags require --adaptive_budget
    for flag, val in [
        ("--pilot_designs", "500"),
        ("--target_passing_designs", "500"),
        ("--min_designs", "500"),
        ("--max_designs", "10000"),
        ("--adaptive_confidence", "0.9"),
    ]:
        args = _parse_configure_args(tmp_path, flag, val)
        with pytest.raises(ValueError, match=f"{flag} requires --adaptive_budget"):
            cli.BinderDesignPipeline(args, tmp_path)

    # --adaptive_budget conflicts with explicit --num_designs
    args = _parse_configure_args(tmp_path, "--adaptive_budget", "--num_designs", "5000")
    with pytest.raises(ValueError, match="cannot be combined with --num_designs"):
        cli.BinderDesignPipeline(args, tmp_path)

    # --adaptive_budget conflicts with --only_inverse_fold
    args = _parse_configure_args(tmp_path, "--adaptive_budget", "--only_inverse_fold")
    with pytest.raises(ValueError, match="cannot be combined with --only_inverse_fold"):
        cli.BinderDesignPipeline(args, tmp_path)

    # --adaptive_budget conflicts with --config design multiplicity / diffusion_samples
    for override in [
        "data.cfg.multiplicity=5",
        "diffusion_samples=4",
        "data.cfg.diffusion_samples=4",
    ]:
        args = _parse_configure_args(tmp_path, "--adaptive_budget", "--config", "design", override)
        with pytest.raises(ValueError, match="cannot be combined with"):
            cli.BinderDesignPipeline(args, tmp_path)

    # Invalid bounds
    for bad_args, pattern in [
        (["--adaptive_budget", "--pilot_designs", "0"], "pilot_designs"),
        (["--adaptive_budget", "--target_passing_designs", "0"], "target_passing_designs"),
        (["--adaptive_budget", "--pilot_designs", "1000", "--min_designs", "500"], "min_designs"),
        (["--adaptive_budget", "--pilot_designs", "1000", "--max_designs", "500"], "max_designs"),
        (
            ["--adaptive_budget", "--pilot_designs", "500", "--min_designs", "2000", "--max_designs", "1000"],
            "max_designs",
        ),
        (["--adaptive_budget", "--adaptive_confidence", "0.4"], "adaptive_confidence"),
        (["--adaptive_budget", "--adaptive_confidence", "1.0"], "adaptive_confidence"),
    ]:
        args = _parse_configure_args(tmp_path, *bad_args)
        with pytest.raises(ValueError, match=pattern):
            cli.BinderDesignPipeline(args, tmp_path)


def test_default_non_adaptive_preserves_10000_designs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    args = _parse_configure_args(tmp_path)
    pipeline = cli.BinderDesignPipeline(args, tmp_path)
    design_cfg = next(s for s in pipeline.steps if s.name == "design").get_config()
    assert design_cfg.diffusion_samples == 10
    assert design_cfg.data.cfg.multiplicity == 1000
    assert pipeline.adaptive_settings is None


def test_configure_adaptive_rejects_partial_steps_and_allows_omitting_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    moldir = tmp_path / "mols"
    moldir.mkdir()

    # Missing analysis -> rejected before execution
    bad_args = _parse_configure_args(
        tmp_path,
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "20",
        "--steps",
        "design",
        "inverse_folding",
        "folding",
    )
    with pytest.raises(ValueError, match="missing: design_folding, affinity, analysis"):
        cli.configure_command(bad_args)

    # All pre-filtering steps without filtering -> succeeds and writes adaptive_filter.yaml
    ok_args = _parse_configure_args(
        tmp_path,
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "20",
        "--steps",
        "design",
        "inverse_folding",
        "folding",
        "design_folding",
        "affinity",
        "analysis",
    )
    cli.configure_command(ok_args)
    out = tmp_path / "out"
    steps_data = yaml.safe_load((out / "steps.yaml").read_text())
    assert [s["name"] for s in steps_data["steps"]] == [
        "design",
        "inverse_folding",
        "folding",
        "design_folding",
        "affinity",
        "analysis",
    ]
    assert steps_data["adaptive_budget"]["enabled"] is True
    assert steps_data["adaptive_budget"]["resolved"] is False
    assert steps_data["adaptive_budget"]["filter_config_file"] == "config/adaptive_filter.yaml"
    assert (out / "config" / "adaptive_filter.yaml").is_file()


# ---------------------------------------------------------------------------
# End-to-end two-stage adaptive execution tests (with real Filter evaluation)
# ---------------------------------------------------------------------------


def _write_fake_esmfold2_scores(design_dir: Path, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    score_dir = design_dir / SCORE_DIR
    score_dir.mkdir(parents=True, exist_ok=True)
    hashes = []
    for _, row in df.iterrows():
        design_file = design_dir / row["file_name"]
        if not design_file.exists():
            design_file.write_text(f"cif {row['id']}")
        request = {"design_id": row["id"], "design_sha256": file_sha256(design_file)}
        input_hash = fingerprint(request)
        hashes.append(input_hash)
        result = {
            "schema_version": 1,
            "model_revision": MODEL_REVISION,
            "esmc_revision": ESMC_REVISION,
            "esm_version": ESM_VERSION,
            "input_hash": input_hash,
            "metrics": {
                SCORE_KEY: float(row[SCORE_KEY]),
                "esmfold2_design_to_target_ipsae": float(row[SCORE_KEY]),
                "esmfold2_target_to_design_ipsae": float(row[SCORE_KEY]),
            },
        }
        (score_dir / f"{row['id']}.input.json").write_text(json.dumps(request))
        (score_dir / f"{row['id']}.json").write_text(json.dumps(result))
        (score_dir / f"{row['id']}.cif").write_text("pred")
        np.savez(score_dir / f"{row['id']}.npz", pae=np.zeros((1, 2, 2)))
    df["esmfold2_input_hash"] = hashes
    return df


def _make_stub_pipeline_executor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pass_pattern_by_stem: dict[str, list[bool]],
    use_esmfold2: bool = False,
    duplicate_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Patch hydra.utils.instantiate so pipeline steps create realistic files on disk."""
    duplicate_indices = duplicate_indices or set()
    recorded: dict[str, Any] = {"calls": [], "generated_ids": [], "filter_counts": []}

    class _StubTask(Task):
        def __init__(self, step_kind: str, cfg: omegaconf.DictConfig):
            self.step_kind = step_kind
            self.cfg = cfg

        def run(self, config=None):
            recorded["calls"].append(
                (
                    self.step_kind,
                    omegaconf.OmegaConf.to_container(self.cfg, resolve=True),
                )
            )
            if self.step_kind == "design":
                out_dir = Path(str(self.cfg.output))
                out_dir.mkdir(parents=True, exist_ok=True)
                yaml_paths = [str(p) for p in self.cfg.data.cfg.yaml_path]
                multiplicity = int(self.cfg.data.cfg.multiplicity)
                diff_samples = int(self.cfg.diffusion_samples)
                skip_existing = bool(self.cfg.data.cfg.skip_existing)
                start_batch = (
                    _completed_sample_prefix(yaml_paths, out_dir, multiplicity, diff_samples)
                    if skip_existing
                    else 0
                )
                total_files = multiplicity * diff_samples
                num_digits = len(str(total_files - 1)) if total_files > 1 else 0
                for batch_idx in range(start_batch, multiplicity):
                    for spec_path in yaml_paths:
                        stem = Path(spec_path).stem
                        for n in range(diff_samples):
                            gidx = batch_idx * diff_samples + n
                            name = f"{stem}_{gidx:0{num_digits}d}" if total_files > 1 else stem
                            (out_dir / f"{name}.cif").write_text(f"design {name}")
                            np.savez(out_dir / f"{name}.npz", design_mask=np.ones(5))
                            recorded["generated_ids"].append(name)
            elif self.step_kind == "inverse_folding":
                in_dir = Path(str(self.cfg.data.design_dir))
                out_dir = Path(str(self.cfg.output))
                out_dir.mkdir(parents=True, exist_ok=True)
                seq_mult = int(self.cfg.data.cfg.multiplicity)
                skip_existing = bool(self.cfg.data.skip_existing)
                for cif in sorted(in_dir.glob("*.cif")):
                    for s in range(seq_mult):
                        if seq_mult > 1:
                            num_digits = len(str(seq_mult - 1))
                            stem = f"{cif.stem}_{s:0{num_digits}d}"
                        else:
                            stem = cif.stem
                        dst_cif = out_dir / f"{stem}.cif"
                        dst_npz = out_dir / f"{stem}.npz"
                        if skip_existing and dst_cif.is_file() and dst_npz.is_file():
                            continue
                        dst_cif.write_text(f"if {stem}")
                        np.savez(dst_npz, design_mask=np.ones(5))
            elif self.step_kind in {"folding", "design_folding", "affinity", "esmfold2_scoring"}:
                pass
            elif self.step_kind == "analysis":
                design_dir = Path(str(self.cfg.design_dir))
                rows = []
                for cif in sorted(design_dir.glob("*.cif")):
                    design_id = cif.stem
                    stem = ab.infer_design_stem(design_id, list(pass_pattern_by_stem.keys()))
                    assert stem is not None
                    # Extract trailing numeric index to look up deterministic pass pattern
                    idx_part = design_id[len(stem) :].lstrip("_")
                    idx_val = int(idx_part.split("_")[0]) if idx_part else 0
                    pattern = pass_pattern_by_stem[stem]
                    passes = pattern[idx_val % len(pattern)]
                    seq = (
                        f"DUPSEQ{stem}"
                        if idx_val in duplicate_indices
                        else f"ACDEF{stem}{idx_val:05d}"
                    )
                    row: dict[str, Any] = {
                        "id": design_id,
                        "file_name": cif.name,
                        "designed_sequence": seq,
                        "bb_rmsd": 1.2 if passes else 4.5,
                        "bb_rmsd_design": 1.1 if passes else 4.2,
                        "rmsd": 1.2 if passes else 4.5,
                        "rmsd_design": 1.1 if passes else 4.2,
                        "designfolding-bb_rmsd": 1.0 if passes else 4.0,
                        "designfolding-rmsd": 1.0 if passes else 4.0,
                        "min_interaction_pae": 2.0,
                        "min_design_to_target_pae": 2.0,
                        "design_to_target_iptm": 0.8 if passes else 0.2,
                        "design_ptm": 0.85 if passes else 0.3,
                        "affinity_probability_binary1": 0.8 if passes else 0.1,
                        "plip_hbonds_refolded": 3.0,
                        "plip_saltbridge_refolded": 1.0,
                        "delta_sasa_refolded": 800.0,
                        "plip_hbonds": 3.0,
                        "plip_saltbridge": 1.0,
                        "delta_sasa_original": 800.0,
                        "ALA_fraction": 0.1,
                        "GLY_fraction": 0.1,
                        "GLU_fraction": 0.1,
                        "LEU_fraction": 0.1,
                        "VAL_fraction": 0.1,
                        "CYS_fraction": 0.0,
                        "bindsite_under_8rmsd": 0.5 if passes else 0.0,
                        "bb_target_aligned<2.5": bool(passes),
                    }
                    if use_esmfold2:
                        row[SCORE_KEY] = 0.75 if passes else 0.15
                    rows.append(row)
                df = pd.DataFrame(rows)
                if use_esmfold2:
                    df = _write_fake_esmfold2_scores(design_dir, df)
                df.to_csv(design_dir / "aggregate_metrics_analyze.csv", index=False)
            elif self.step_kind == "filtering":
                design_dir = Path(str(self.cfg.design_dir))
                df = pd.read_csv(design_dir / "aggregate_metrics_analyze.csv")
                recorded["filter_counts"].append(len(df))

    real_instantiate = cli.hydra.utils.instantiate

    def fake_instantiate(cfg, *args, **kwargs):
        target = cfg.get("_target_")
        if target == "boltzgen.task.filter.filter.Filter" and "outdir" in kwargs:
            # Real Filter instantiation inside evaluate_pilot_and_plan_budget!
            return real_instantiate(cfg, *args, **kwargs)
        if target == "boltzgen.task.predict.predict.Predict":
            if "yaml_path" in cfg.data.cfg:
                return _StubTask("design", cfg)
            if cfg.get("writer", {}).get("_target_", "").endswith("AffinityWriter"):
                return _StubTask("affinity", cfg)
            if cfg.get("writer", {}).get("designfolding", False):
                return _StubTask("design_folding", cfg)
            if cfg.get("writer", {}).get("_target_", "").endswith("FoldingWriter"):
                return _StubTask("folding", cfg)
            return _StubTask("inverse_folding", cfg)
        if target == "boltzgen.task.predict.predict_solublempnn.PredictSolubleMPNN":
            return _StubTask("inverse_folding", cfg)
        if target == "boltzgen.task.esmfold2.score.ESMFold2Score":
            return _StubTask("esmfold2_scoring", cfg)
        if target == "boltzgen.task.analyze.analyze.Analyze":
            return _StubTask("analysis", cfg)
        if target == "boltzgen.task.filter.filter.Filter":
            return _StubTask("filtering", cfg)
        return real_instantiate(cfg, *args, **kwargs)

    monkeypatch.setattr(cli.hydra.utils, "instantiate", fake_instantiate)
    return recorded


def test_end_to_end_adaptive_expansion_and_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", lambda: [])

    moldir = tmp_path / "mols"
    moldir.mkdir()
    # 20% pass rate (2 of every 10 designs pass)
    pattern = [True, False, False, False, False]
    rec = _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": pattern}, use_esmfold2=False
    )

    cfg_args = _parse_configure_args(
        tmp_path,
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "10",
        "--target_passing_designs",
        "6",
        "--max_designs",
        "60",
        "--adaptive_confidence",
        "0.5",
        "--diffusion_batch_size",
        "2",
    )
    cli.configure_command(cfg_args)

    out_dir = tmp_path / "out"
    exec_args = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess"]
    )
    cli.execute_command(exec_args)

    # Pilot: 10 designs (5 batches x 2), 2 pass (20%), point estimate -> need 4 more passing -> +20 designs -> 30 total (15 batches)
    receipt = json.loads((out_dir / ab.ADAPTIVE_BUDGET_FILENAME).read_text())
    assert receipt["status"] == "resolved"
    assert receipt["decision"]["selected_num_designs"] == 30
    assert receipt["decision"]["target_batches"] == 15
    assert receipt["decision"]["additional_designs"] == 20
    assert receipt["decision"]["needs_expansion"] is True
    assert receipt["per_target"]["target"]["passing_designs"] == 2
    assert receipt["per_target"]["target"]["raw_pass_rate"] == pytest.approx(0.2)

    # Pilot designs were generated once and NEVER regenerated in Stage 2 (10 + 20 = 30 total)
    assert len(rec["generated_ids"]) == 30
    # Filtering ran ONCE on all 30 designs
    assert rec["filter_counts"] == [30]

    # Stage 2 configs persisted with reuse enabled and resolved steps.yaml
    design_cfg = omegaconf.OmegaConf.load(out_dir / "config" / "design.yaml")
    assert design_cfg.data.cfg.multiplicity == 15
    assert design_cfg.data.cfg.skip_existing is True
    assert omegaconf.OmegaConf.load(out_dir / "config" / "folding.yaml").data.skip_existing is True
    assert omegaconf.OmegaConf.load(out_dir / "config" / "affinity.yaml").data.skip_existing is True
    assert omegaconf.OmegaConf.load(out_dir / "config" / "analysis.yaml").data.skip_existing is True

    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is True
    assert steps_data["adaptive_budget"]["selected_num_designs"] == 30

    # Re-running execute on resolved config does NOT re-estimate or regenerate anything
    prev_gen_count = len(rec["generated_ids"])
    cli.execute_command(exec_args)
    assert len(rec["generated_ids"]) == prev_gen_count
    assert rec["filter_counts"] == [30, 30]

    # Running execute --steps filtering on resolved config runs ONLY filtering
    calls_before = len(rec["calls"])
    filter_only_args = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess", "--steps", "filtering"]
    )
    cli.execute_command(filter_only_args)
    new_steps = [name for name, _ in rec["calls"][calls_before:]]
    assert new_steps == ["filtering"]


def test_end_to_end_adaptive_skips_stage2_when_pilot_suffices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", lambda: [])

    moldir = tmp_path / "mols"
    moldir.mkdir()
    # 80% pass rate -> 8/10 pass in pilot >= target_passing_designs=5
    pattern = [True, True, True, True, False]
    rec = _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": pattern}, use_esmfold2=False
    )

    cfg_args = _parse_configure_args(
        tmp_path,
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "10",
        "--target_passing_designs",
        "5",
        "--max_designs",
        "60",
        "--diffusion_batch_size",
        "2",
    )
    cli.configure_command(cfg_args)
    out_dir = tmp_path / "out"
    exec_args = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess"]
    )
    cli.execute_command(exec_args)

    receipt = json.loads((out_dir / ab.ADAPTIVE_BUDGET_FILENAME).read_text())
    assert receipt["decision"]["needs_expansion"] is False
    assert receipt["decision"]["additional_designs"] == 0
    assert receipt["decision"]["selected_num_designs"] == 10

    step_names_run = [name for name, _ in rec["calls"]]
    assert step_names_run.count("design") == 1
    assert step_names_run.count("analysis") == 1
    assert step_names_run.count("filtering") == 1
    assert rec["filter_counts"] == [10]


def test_end_to_end_polymer_esmfold2_and_rng_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", lambda: [])
    monkeypatch.setattr(
        "boltzgen.task.esmfold2.runtime.resolve_python",
        lambda python, require_cuda=True: Path("/fake/python"),
    )

    moldir = tmp_path / "mols"
    moldir.mkdir()
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()
    # 50% pass rate with ESMFold2 scoring enabled
    rec = _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=True
    )

    args = cli.build_parser().parse_args(
        [
            "configure",
            str(tmp_path / "target.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--protocol",
            "protein-anything",
            "--moldir",
            str(moldir),
            "--design_checkpoints",
            str(ckpt),
            "--solublempnn_checkpoint",
            str(ckpt),
            "--folding_checkpoint",
            str(ckpt),
            "--devices",
            "1",
            "--use_kernels",
            "false",
            "--adaptive_budget",
            "--pilot_designs",
            "4",
            "--target_passing_designs",
            "4",
            "--max_designs",
            "20",
            "--adaptive_confidence",
            "0.5",
            "--steps",
            "design",
            "inverse_folding",
            "folding",
            "design_folding",
            "esmfold2_scoring",
            "analysis",
        ]
    )
    cli.configure_command(args)

    random.seed(12345)
    np.random.seed(12345)
    expected_py = random.Random(12345).random()
    expected_np = np.random.RandomState(12345).random()

    out_dir = tmp_path / "out"
    exec_args = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess"]
    )
    cli.execute_command(exec_args)

    # RNG state must be preserved across internal Filter evaluation
    assert random.random() == expected_py
    assert np.random.random() == expected_np

    # No stray final_ranked_designs created because filtering was omitted from --steps
    assert not (out_dir / "final_ranked_designs").exists()
    assert rec["filter_counts"] == []

    # Polymer protocol Stage 2 sets esmfold2_scoring.reuse=True and keeps analysis.data.skip_existing=False
    assert omegaconf.OmegaConf.load(out_dir / "config" / "esmfold2_scoring.yaml").reuse is True
    assert (
        omegaconf.OmegaConf.load(out_dir / "config" / "analysis.yaml").data.skip_existing
        is False
    )
    receipt = json.loads((out_dir / ab.ADAPTIVE_BUDGET_FILENAME).read_text())
    assert receipt["decision"]["selected_num_designs"] == 8


def test_end_to_end_multi_target_governed_by_hardest_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", lambda: [])

    moldir = tmp_path / "mols"
    moldir.mkdir()
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()
    # easy_t: 80% pass rate; hard_t: 20% pass rate
    _make_stub_pipeline_executor(
        monkeypatch,
        pass_pattern_by_stem={
            "easy_t": [True, True, True, True, False],
            "hard_t": [True, False, False, False, False],
        },
        use_esmfold2=False,
    )

    args = cli.build_parser().parse_args(
        [
            "configure",
            str(tmp_path / "easy_t.yaml"),
            str(tmp_path / "hard_t.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--protocol",
            "protein-small_molecule",
            "--moldir",
            str(moldir),
            "--design_checkpoints",
            str(ckpt),
            "--inverse_fold_checkpoint",
            str(ckpt),
            "--folding_checkpoint",
            str(ckpt),
            "--affinity_checkpoint",
            str(ckpt),
            "--devices",
            "1",
            "--use_kernels",
            "false",
            "--adaptive_budget",
            "--pilot_designs",
            "10",
            "--target_passing_designs",
            "6",
            "--max_designs",
            "50",
            "--adaptive_confidence",
            "0.5",
            "--diffusion_batch_size",
            "2",
        ]
    )
    cli.configure_command(args)
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    receipt = json.loads((out_dir / ab.ADAPTIVE_BUDGET_FILENAME).read_text())
    assert receipt["decision"]["governing_target"] == "hard_t"
    assert receipt["decision"]["selected_num_designs"] == 30
    assert receipt["per_target"]["easy_t"]["selected_num_designs"] == 10
    assert receipt["per_target"]["hard_t"]["selected_num_designs"] == 30


def test_configure_reuse_respects_fingerprint_and_fresh_run_clears_stale_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", lambda: [])

    moldir = tmp_path / "mols"
    moldir.mkdir()
    _make_stub_pipeline_executor(
        monkeypatch,
        pass_pattern_by_stem={"target": [True, False, False, False, False]},
        use_esmfold2=False,
    )

    base_flags = [
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "10",
        "--target_passing_designs",
        "6",
        "--max_designs",
        "60",
        "--adaptive_confidence",
        "0.5",
        "--diffusion_batch_size",
        "2",
    ]
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags))
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    # 1. --reuse with same adaptive/hard-filter settings (even different --budget) reuses resolved 30
    cli.configure_command(
        _parse_configure_args(tmp_path, *base_flags, "--reuse", "--budget", "15")
    )
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is True
    assert steps_data["adaptive_budget"]["selected_num_designs"] == 30
    assert omegaconf.OmegaConf.load(out_dir / "config" / "design.yaml").data.cfg.multiplicity == 15

    # 2. --reuse with changed hard filter threshold invalidates cached decision -> unresolved
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--refolding_rmsd_threshold", "2.0"
        )
    )
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is False
    assert omegaconf.OmegaConf.load(out_dir / "config" / "design.yaml").data.cfg.multiplicity == 5

    # 3. Fresh run (no --reuse) deletes stale adaptive_budget.json and starts unresolved
    assert (out_dir / ab.ADAPTIVE_BUDGET_FILENAME).is_file()
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags))
    assert not (out_dir / ab.ADAPTIVE_BUDGET_FILENAME).exists()
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is False


def test_unresolved_adaptive_execute_rejects_partial_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    cli.configure_command(
        _parse_configure_args(
            tmp_path, "--moldir", str(moldir), "--adaptive_budget", "--pilot_designs", "10"
        )
    )
    out_dir = tmp_path / "out"
    bad_exec = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess", "--steps", "filtering"]
    )
    with pytest.raises(ValueError, match="Unresolved adaptive_budget"):
        cli.execute_command(bad_exec)


def test_missing_analyzed_target_fails_fast_instead_of_expanding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    cli.configure_command(
        _parse_configure_args(
            tmp_path, "--moldir", str(moldir), "--adaptive_budget", "--pilot_designs", "4"
        )
    )
    out_dir = tmp_path / "out"
    design_dir = out_dir / "intermediate_designs_inverse_folded"
    design_dir.mkdir(parents=True, exist_ok=True)
    # Write a CSV containing only an unrelated stem, so configured 'target' has 0 rows
    pd.DataFrame(
        [
            {
                "id": "other_0",
                "file_name": "other_0.cif",
                "designed_sequence": "ACDEF",
                "bb_rmsd": 1.0,
                "bb_rmsd_design": 1.0,
                "designfolding-bb_rmsd": 1.0,
                "min_interaction_pae": 1.0,
                "min_design_to_target_pae": 1.0,
                "design_to_target_iptm": 0.9,
                "design_ptm": 0.9,
                "ALA_fraction": 0.1,
                "GLY_fraction": 0.1,
                "GLU_fraction": 0.1,
                "LEU_fraction": 0.1,
                "VAL_fraction": 0.1,
                "CYS_fraction": 0.0,
            }
        ]
    ).to_csv(design_dir / "aggregate_metrics_analyze.csv", index=False)

    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    with pytest.raises(RuntimeError, match="No analyzed pilot designs found for target 'target'"):
        ab.evaluate_pilot_and_plan_budget(
            output_dir=out_dir,
            adaptive_meta=steps_data["adaptive_budget"],
            design_config_path=out_dir / "config" / "design.yaml",
            filter_config_path=out_dir / "config" / "filtering.yaml",
        )


def test_padding_transition_between_pilot_and_stage2_reuses_exact_prefix(
    tmp_path: Path,
) -> None:
    # Pilot: 100 designs (batch_size=10, multiplicity=10 -> target_00..target_99, 2 digits)
    design_dir = tmp_path / "intermediate_designs"
    design_dir.mkdir()
    for i in range(100):
        (design_dir / f"target_{i:02d}.cif").write_text("cif")
        (design_dir / f"target_{i:02d}.npz").write_text("npz")
    # Stage 2: 1000 designs (batch_size=10, multiplicity=100 -> 3 digits)
    completed = _completed_sample_prefix(
        [str(tmp_path / "target.yaml")], design_dir, multiplicity=100, diffusion_samples=10
    )
    assert completed == 10
