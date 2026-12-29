"""Tests for two-stage adaptive sampling budget selection and pipeline orchestration."""

# ruff: noqa: INP001, PLR2004

from __future__ import annotations

import json
import math
import random
from pathlib import Path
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
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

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

    # Pilot config stays immutable while Stage 2 configs live under config/stage2/
    pilot_design_cfg = omegaconf.OmegaConf.load(out_dir / "config" / "design.yaml")
    assert pilot_design_cfg.data.cfg.multiplicity == 5
    assert pilot_design_cfg.data.cfg.skip_existing is False

    stage2_dir = out_dir / "config" / ab.ADAPTIVE_STAGE2_SUBDIR
    design_cfg = omegaconf.OmegaConf.load(stage2_dir / "design.yaml")
    assert design_cfg.data.cfg.multiplicity == 15
    assert design_cfg.data.cfg.skip_existing is True
    assert omegaconf.OmegaConf.load(stage2_dir / "folding.yaml").data.skip_existing is True
    assert omegaconf.OmegaConf.load(stage2_dir / "affinity.yaml").data.skip_existing is True
    assert omegaconf.OmegaConf.load(stage2_dir / "analysis.yaml").data.skip_existing is True

    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is True
    assert steps_data["adaptive_budget"]["selected_num_designs"] == 30
    assert steps_data["steps"][0]["config_file"] == "config/stage2/design.yaml"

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
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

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
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)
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

    # Polymer protocol Stage 2 keeps pilot config immutable and writes Stage 2 under config/stage2/
    assert omegaconf.OmegaConf.load(out_dir / "config" / "esmfold2_scoring.yaml").reuse is False
    stage2_dir = out_dir / "config" / ab.ADAPTIVE_STAGE2_SUBDIR
    assert omegaconf.OmegaConf.load(stage2_dir / "esmfold2_scoring.yaml").reuse is True
    assert (
        omegaconf.OmegaConf.load(stage2_dir / "analysis.yaml").data.skip_existing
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
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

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
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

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

    # 2. --reuse with changed hard filter threshold invalidates cached decision & removes stale receipt
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--refolding_rmsd_threshold", "2.0"
        )
    )
    assert not (out_dir / ab.ADAPTIVE_BUDGET_FILENAME).exists()
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is False
    assert omegaconf.OmegaConf.load(out_dir / "config" / "design.yaml").data.cfg.multiplicity == 5

    # 3. Fresh run (no --reuse) into a directory with existing design outputs is rejected
    with pytest.raises(ValueError, match="already contains existing design"):
        cli.configure_command(_parse_configure_args(tmp_path, *base_flags))

    # 4. Fresh run into a directory with only a stale adaptive_budget.json (no designs) removes it
    clean_out = tmp_path / "clean_out"
    clean_out.mkdir()
    (clean_out / ab.ADAPTIVE_BUDGET_FILENAME).write_text('{"status": "resolved"}')
    fresh_args = _parse_configure_args(tmp_path, *base_flags)
    fresh_args.output = clean_out
    cli.configure_command(fresh_args)
    assert not (clean_out / ab.ADAPTIVE_BUDGET_FILENAME).exists()
    steps_data = yaml.safe_load((clean_out / "steps.yaml").read_text())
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


# ---------------------------------------------------------------------------
# Deep-review regression tests
# ---------------------------------------------------------------------------


def test_batch_rounding_never_exceeds_max_designs_and_rejects_unfit_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)

    # pilot=10, max=11, bs=10, zero passes -> stays at 1 batch (10 <= 11), never 20
    settings = ab.AdaptiveBudgetSettings(
        pilot_designs=10,
        target_passing_designs=5,
        min_designs=10,
        max_designs=11,
        confidence=0.95,
    )
    est = ab.estimate_target_budget(
        target="tight",
        pilot_backbones=10,
        analyzed_designs=10,
        unique_designs=10,
        passing_designs=0,
        settings=settings,
        diffusion_batch_size=10,
    )
    assert est.target_batches == 1
    assert est.effective_total_designs == 10
    assert est.selected_num_designs == 10
    assert est.capped_at_max is True

    # pilot=10, max=25, bs=10, 20% pass rate, target 6 -> uncapped 30 capped to 20 <= 25
    settings2 = ab.AdaptiveBudgetSettings(
        pilot_designs=10,
        target_passing_designs=6,
        min_designs=10,
        max_designs=25,
        confidence=0.5,
    )
    est2 = ab.estimate_target_budget(
        target="cap25",
        pilot_backbones=10,
        analyzed_designs=10,
        unique_designs=10,
        passing_designs=2,
        settings=settings2,
        diffusion_batch_size=10,
    )
    assert est2.target_batches == 2
    assert est2.effective_total_designs == 20
    assert est2.capped_at_max is True

    # Explicit --diffusion_batch_size where rounded pilot exceeds --max_designs -> rejected
    bad_args = _parse_configure_args(
        tmp_path,
        "--adaptive_budget",
        "--pilot_designs",
        "11",
        "--max_designs",
        "15",
        "--diffusion_batch_size",
        "10",
    )
    with pytest.raises(ValueError, match="cannot fit the batch-rounded pilot"):
        cli.BinderDesignPipeline(bad_args, tmp_path)

    # Auto diffusion_batch_size falls back to 1 when 10 cannot fit pilot=105, max=105
    auto_args = _parse_configure_args(
        tmp_path,
        "--adaptive_budget",
        "--pilot_designs",
        "105",
        "--max_designs",
        "105",
    )
    pipeline = cli.BinderDesignPipeline(auto_args, tmp_path)
    assert pipeline.diffusion_batch_size == 1
    assert pipeline.num_batches == 105


def test_nested_config_overrides_and_edited_configs_cannot_bypass_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    # Nested dict and bracket OmegaConf overrides on design are caught
    for step, override in [
        ("design", "data.cfg={multiplicity: 35}"),
        ("design", "data.cfg[multiplicity]=35"),
        ("design", "data.cfg.skip_existing=false"),
        ("folding", "data.skip_existing=false"),
        ("esmfold2_scoring", "reuse=false"),
    ]:
        args = _parse_configure_args(
            tmp_path, "--adaptive_budget", "--config", step, override
        )
        with pytest.raises(ValueError, match="cannot be combined with"):
            cli.BinderDesignPipeline(args, tmp_path)

    # AdaptiveBudgetSettings validates bounds directly (catches edited steps.yaml)
    with pytest.raises(ValueError, match="max_designs"):
        ab.AdaptiveBudgetSettings(
            pilot_designs=10, target_passing_designs=10, min_designs=10, max_designs=0
        )
    with pytest.raises(ValueError, match="max_designs"):
        ab.AdaptiveBudgetSettings(
            pilot_designs=10, target_passing_designs=10, min_designs=50, max_designs=20
        )

    # Editing config/design.yaml multiplicity past max_designs fails before Stage 1 runs
    moldir = tmp_path / "mols"
    moldir.mkdir()
    cli.configure_command(
        _parse_configure_args(
            tmp_path,
            "--moldir",
            str(moldir),
            "--adaptive_budget",
            "--pilot_designs",
            "4",
            "--max_designs",
            "20",
        )
    )
    out_dir = tmp_path / "out"
    design_yaml = out_dir / "config" / "design.yaml"
    dcfg = omegaconf.OmegaConf.load(design_yaml)
    dcfg.data.cfg.multiplicity = 35
    omegaconf.OmegaConf.save(dcfg, design_yaml)

    exec_args = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess"]
    )
    with pytest.raises(ValueError, match="exceeds adaptive max_designs"):
        cli.execute_command(exec_args)

    # Editing config/inverse_folding.yaml multiplicity to 0 is rejected (not coerced to 1)
    dcfg.data.cfg.multiplicity = 4
    omegaconf.OmegaConf.save(dcfg, design_yaml)
    if_yaml = out_dir / "config" / "inverse_folding.yaml"
    ifcfg = omegaconf.OmegaConf.load(if_yaml)
    ifcfg.data.cfg.multiplicity = 0
    omegaconf.OmegaConf.save(ifcfg, if_yaml)
    with pytest.raises(ValueError, match=r"inverse_folding data\.cfg\.multiplicity"):
        cli.execute_command(exec_args)


def test_exact_integer_ceiling_at_point_estimate_and_capped_summary_wording(
    tmp_path: Path,
) -> None:
    # 9/500 passing, goal 18, confidence 0.5 -> exactly 500 more (1000 total, NOT 1010)
    est1 = ab.estimate_target_budget(
        target="exact1",
        pilot_backbones=500,
        analyzed_designs=500,
        unique_designs=500,
        passing_designs=9,
        settings=ab.AdaptiveBudgetSettings(
            pilot_designs=500,
            target_passing_designs=18,
            min_designs=500,
            max_designs=60000,
            confidence=0.5,
        ),
        diffusion_batch_size=10,
    )
    assert est1.selected_num_designs == 1000
    assert est1.effective_total_designs == 1000

    # 7/10 passing, goal 28, confidence 0.5 -> exactly 30 more (40 total, NOT 50)
    est2 = ab.estimate_target_budget(
        target="exact2",
        pilot_backbones=10,
        analyzed_designs=10,
        unique_designs=10,
        passing_designs=7,
        settings=ab.AdaptiveBudgetSettings(
            pilot_designs=10,
            target_passing_designs=28,
            min_designs=10,
            max_designs=60000,
            confidence=0.5,
        ),
        diffusion_batch_size=10,
    )
    assert est2.selected_num_designs == 40
    assert est2.effective_total_designs == 40

    # Capped miss summary must report cap exhaustion + shortfall, not "already meets target"
    capped_settings = ab.AdaptiveBudgetSettings(
        pilot_designs=10,
        target_passing_designs=100,
        min_designs=10,
        max_designs=10,
        confidence=0.95,
    )
    capped_est = ab.estimate_target_budget(
        target="hard",
        pilot_backbones=10,
        analyzed_designs=10,
        unique_designs=10,
        passing_designs=2,
        settings=capped_settings,
        diffusion_batch_size=10,
    )
    plan = ab.AdaptiveBudgetPlan(
        config_fingerprint="abc",
        config_fingerprint_inputs={},
        settings=capped_settings,
        pilot_actual_designs=10,
        pilot_batches=1,
        existing_batches=1,
        diffusion_batch_size=10,
        sequences_per_backbone=1,
        selected_num_designs=10,
        target_batches=1,
        effective_total_designs=10,
        additional_batches=0,
        additional_designs=0,
        needs_expansion=False,
        capped_at_max=True,
        governing_target="hard",
        per_target={"hard": capped_est},
        filters=[],
    )
    summary = ab.format_adaptive_summary(plan, tmp_path / "adaptive_budget.json")
    assert "already meets target" not in summary
    assert "reached max_designs cap" in summary
    assert "shortfall=98" in summary


def test_infer_design_stem_supports_numeric_yml_and_writer_suffix() -> None:
    assert ab.infer_design_stem("binder_1_000", ["binder_1"]) == "binder_1"
    assert ab.infer_design_stem("binder_1_000_0", ["binder_1"]) == "binder_1"
    assert ab.infer_design_stem("binder_1_000", ["binder", "binder_1"]) == "binder_1"
    assert (
        ab.infer_design_stem("a_0_run", ["a"], design_file_suffix="_run") == "a"
    )
    assert (
        ab.infer_design_stem("a_0_run_0", ["a"], design_file_suffix="_run") == "a"
    )
    assert (
        ab.infer_design_stem(
            "a_0_run_0_if",
            ["a"],
            design_file_suffix="_run",
            inverse_fold_file_suffix="_if",
        )
        == "a"
    )

    # Ambiguous multi-target stems (binder + binder_1) rejected during design validation
    cfg = omegaconf.OmegaConf.create(
        {
            "diffusion_samples": 1,
            "data": {"cfg": {"yaml_path": ["binder.yml", "binder_1.yml"], "multiplicity": 2}},
        }
    )
    with pytest.raises(ValueError, match="Ambiguous design specification stems"):
        ab.validate_adaptive_design_config(
            cfg, ab.AdaptiveBudgetSettings(pilot_designs=2, min_designs=2, max_designs=10)
        )


def _write_minimal_raw_and_analyzed(
    out_dir: Path,
    *,
    raw_indices_by_stem: dict[str, list[int]],
    analyzed_counts_by_stem: dict[str, tuple[int, int]],
    skip_inverse_folding: bool = True,
) -> tuple[Path, Path]:
    raw_dir = out_dir / "intermediate_designs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    design_dir = raw_dir if skip_inverse_folding else out_dir / "intermediate_designs_inverse_folded"
    design_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for stem, indices in raw_indices_by_stem.items():
        total_raw = max(indices) + 1 if indices else 1
        num_digits = len(str(max(total_raw - 1, 1)))
        for idx in indices:
            name = f"{stem}_{idx:0{num_digits}d}"
            (raw_dir / f"{name}.cif").write_text(f"cif {name}")
            np.savez(raw_dir / f"{name}.npz", design_mask=np.ones(4))
            if not skip_inverse_folding:
                (design_dir / f"{name}.cif").write_text(f"if {name}")
                np.savez(design_dir / f"{name}.npz", design_mask=np.ones(4))

        n_analyzed, n_passing = analyzed_counts_by_stem[stem]
        for pos, idx in enumerate(indices[:n_analyzed]):
            name = f"{stem}_{idx:0{num_digits}d}"
            passes = pos < n_passing
            rows.append(
                {
                    "id": name,
                    "file_name": f"{name}.cif",
                    "designed_sequence": f"SEQ{stem}{idx:05d}",
                    "bb_rmsd": 1.0 if passes else 5.0,
                    "bb_rmsd_design": 1.0 if passes else 5.0,
                    "rmsd": 1.0 if passes else 5.0,
                    "rmsd_design": 1.0 if passes else 5.0,
                    "designfolding-bb_rmsd": 1.0 if passes else 5.0,
                    "designfolding-rmsd": 1.0 if passes else 5.0,
                    "min_interaction_pae": 1.0,
                    "min_design_to_target_pae": 1.0,
                    "design_to_target_iptm": 0.8 if passes else 0.1,
                    "design_ptm": 0.8 if passes else 0.1,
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
                }
            )
    pd.DataFrame(rows).to_csv(design_dir / "aggregate_metrics_analyze.csv", index=False)
    return raw_dir, design_dir


def test_reused_pool_with_failed_folds_and_holes_uses_on_disk_inventory(
    tmp_path: Path,
) -> None:
    # Case 1: 200 completed raw backbones on disk, 150 analyzed (50 failed folds), 80 passing
    out1 = tmp_path / "run_failed_folds"
    raw_dir, design_dir = _write_minimal_raw_and_analyzed(
        out1,
        raw_indices_by_stem={"target": list(range(200))},
        analyzed_counts_by_stem={"target": (150, 80)},
    )
    design_yaml = out1 / "design.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "output": str(raw_dir),
                "diffusion_samples": 10,
                "data": {
                    "cfg": {
                        "yaml_path": [str(tmp_path / "target.yaml")],
                        "multiplicity": 10,
                        "diffusion_samples": 10,
                    }
                },
            }
        ),
        design_yaml,
    )
    filter_yaml = out1 / "filtering.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "_target_": "boltzgen.task.filter.filter.Filter",
                "design_dir": str(design_dir),
                "outdir": str(out1),
                "use_affinity": True,
                "from_inverse_folded": False,
                "filter_designfolding": False,
                "filter_cysteine": False,
            }
        ),
        filter_yaml,
    )
    plan = ab.evaluate_pilot_and_plan_budget(
        output_dir=out1,
        adaptive_meta={
            "pilot_designs": 100,
            "target_passing_designs": 100,
            "min_designs": 100,
            "max_designs": 1000,
            "confidence": 0.5,
        },
        design_config_path=design_yaml,
        filter_config_path=filter_yaml,
    )
    est = plan.per_target["target"]
    assert est.existing_backbones == 200
    assert est.raw_pass_rate == pytest.approx(0.4)
    assert plan.selected_num_designs == 250
    assert plan.target_batches == 25
    assert plan.existing_batches == 20
    assert plan.needs_expansion is True
    assert plan.additional_batches == 5
    assert plan.additional_designs == 50

    # Case 2: Holes in raw IDs {0, 1, 3} with bs=2 -> completed_batches=1, additional_batches=2
    out2 = tmp_path / "run_holes"
    raw_dir2, design_dir2 = _write_minimal_raw_and_analyzed(
        out2,
        raw_indices_by_stem={"target": [0, 1, 3]},
        analyzed_counts_by_stem={"target": (3, 2)},
    )
    design_yaml2 = out2 / "design.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "output": str(raw_dir2),
                "diffusion_samples": 2,
                "data": {
                    "cfg": {
                        "yaml_path": [str(tmp_path / "target.yaml")],
                        "multiplicity": 2,
                        "diffusion_samples": 2,
                    }
                },
            }
        ),
        design_yaml2,
    )
    filter_yaml2 = out2 / "filtering.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "_target_": "boltzgen.task.filter.filter.Filter",
                "design_dir": str(design_dir2),
                "outdir": str(out2),
                "use_affinity": True,
                "from_inverse_folded": False,
                "filter_designfolding": False,
                "filter_cysteine": False,
            }
        ),
        filter_yaml2,
    )
    plan2 = ab.evaluate_pilot_and_plan_budget(
        output_dir=out2,
        adaptive_meta={
            "pilot_designs": 4,
            "target_passing_designs": 3,
            "min_designs": 4,
            "max_designs": 20,
            "confidence": 0.5,
        },
        design_config_path=design_yaml2,
        filter_config_path=filter_yaml2,
    )
    assert plan2.existing_batches == 1
    assert plan2.target_batches == 3
    assert plan2.additional_batches == 2
    assert plan2.additional_designs == 4


def test_asymmetric_multi_target_reuse_does_not_expand_from_satisfied_target(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "asym"
    raw_dir, design_dir = _write_minimal_raw_and_analyzed(
        out_dir,
        raw_indices_by_stem={
            "target_a": list(range(1000)),
            "target_b": list(range(100)),
        },
        analyzed_counts_by_stem={
            "target_a": (1000, 600),
            "target_b": (100, 80),
        },
    )
    design_yaml = out_dir / "design.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "output": str(raw_dir),
                "diffusion_samples": 10,
                "data": {
                    "cfg": {
                        "yaml_path": [
                            str(tmp_path / "target_a.yaml"),
                            str(tmp_path / "target_b.yaml"),
                        ],
                        "multiplicity": 10,
                        "diffusion_samples": 10,
                    }
                },
            }
        ),
        design_yaml,
    )
    filter_yaml = out_dir / "filtering.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "_target_": "boltzgen.task.filter.filter.Filter",
                "design_dir": str(design_dir),
                "outdir": str(out_dir),
                "use_affinity": True,
                "from_inverse_folded": False,
                "filter_designfolding": False,
                "filter_cysteine": False,
            }
        ),
        filter_yaml,
    )

    # Subcase A: both targets already meet target_passing=50 -> target_batches stays at shared prefix 10
    plan_a = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_dir,
        adaptive_meta={
            "pilot_designs": 100,
            "target_passing_designs": 50,
            "min_designs": 100,
            "max_designs": 1000,
            "confidence": 0.5,
        },
        design_config_path=design_yaml,
        filter_config_path=filter_yaml,
    )
    assert plan_a.needs_expansion is False
    assert plan_a.target_batches == 10
    assert plan_a.effective_total_designs == 100
    assert plan_a.additional_designs == 0

    # Subcase B: target_a already meets 500, target_b needs 625 -> target_b governs (63 batches, not 100!)
    plan_b = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_dir,
        adaptive_meta={
            "pilot_designs": 100,
            "target_passing_designs": 500,
            "min_designs": 100,
            "max_designs": 1000,
            "confidence": 0.5,
        },
        design_config_path=design_yaml,
        filter_config_path=filter_yaml,
    )
    assert plan_b.governing_target == "target_b"
    assert plan_b.selected_num_designs == 625
    assert plan_b.target_batches == 63
    assert plan_b.additional_batches == 53
    assert plan_b.additional_designs == 530
    assert plan_b.needs_expansion is True


def test_interrupted_stage2_handoff_recovers_without_doubling_pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    rec = _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )

    cfg_args = _parse_configure_args(
        tmp_path,
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "4",
        "--target_passing_designs",
        "4",
        "--max_designs",
        "20",
        "--adaptive_confidence",
        "0.5",
        "--diffusion_batch_size",
        "2",
    )
    cli.configure_command(cfg_args)
    out_dir = tmp_path / "out"

    # Inject I/O failure right before replacing steps.yaml
    real_save_yaml = ab._atomic_save_yaml
    fail_once = {"triggered": False}

    def flaky_save_yaml(data, path):
        if not fail_once["triggered"]:
            fail_once["triggered"] = True
            raise OSError("simulated crash before steps.yaml swap")
        return real_save_yaml(data, path)

    monkeypatch.setattr(ab, "_atomic_save_yaml", flaky_save_yaml)

    exec_args = cli.build_parser().parse_args(
        ["execute", str(out_dir), "--no_subprocess"]
    )
    with pytest.raises(OSError, match="simulated crash"):
        cli.execute_command(exec_args)

    # Pilot config MUST still be untouched (multiplicity=2), steps.yaml still unresolved
    assert omegaconf.OmegaConf.load(out_dir / "config" / "design.yaml").data.cfg.multiplicity == 2
    assert yaml.safe_load((out_dir / "steps.yaml").read_text())["adaptive_budget"]["resolved"] is False
    assert (out_dir / ab.ADAPTIVE_BUDGET_FILENAME).is_file()
    assert len(rec["generated_ids"]) == 4

    # Retry execute -> recovers original decision (8 total, NOT 16!) and generates only 4 more
    cli.execute_command(exec_args)
    receipt = json.loads((out_dir / ab.ADAPTIVE_BUDGET_FILENAME).read_text())
    assert receipt["decision"]["selected_num_designs"] == 8
    assert len(rec["generated_ids"]) == 8
    assert rec["filter_counts"] == [8]
    assert yaml.safe_load((out_dir / "steps.yaml").read_text())["adaptive_budget"]["resolved"] is True


def test_fingerprint_tracks_overrides_dedup_metrics_scoring_and_normalized_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )

    # --config inverse_folding data.cfg.multiplicity=2 matches on --reuse
    base_if_override = [
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "4",
        "--target_passing_designs",
        "4",
        "--max_designs",
        "20",
        "--adaptive_confidence",
        "0.5",
        "--config",
        "inverse_folding",
        "data.cfg.multiplicity=2",
    ]
    cli.configure_command(_parse_configure_args(tmp_path, *base_if_override))
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )
    receipt = json.loads((out_dir / ab.ADAPTIVE_BUDGET_FILENAME).read_text())
    assert receipt["parameters"]["sequences_per_backbone"] == 2

    # Identical --reuse (plus explicit default --filter_biased true) hits the cache!
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_if_override, "--reuse", "--filter_biased", "true"
        )
    )
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is True

    # Changing --metrics_override (which affects duplicate selection) invalidates the cache
    cli.configure_command(
        _parse_configure_args(
            tmp_path,
            *base_if_override,
            "--reuse",
            "--metrics_override",
            "design_ptm=4",
        )
    )
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert steps_data["adaptive_budget"]["resolved"] is False

    # Unit check: ESMFold2 scoring seed & YAML path identity change fingerprint
    settings = ab.AdaptiveBudgetSettings(pilot_designs=10, min_designs=10, max_designs=100)
    d1 = omegaconf.OmegaConf.create(
        {"diffusion_samples": 1, "data": {"cfg": {"yaml_path": [str(tmp_path / "a" / "t.yaml")]}}}
    )
    d2 = omegaconf.OmegaConf.create(
        {"diffusion_samples": 1, "data": {"cfg": {"yaml_path": [str(tmp_path / "b" / "t.yaml")]}}}
    )
    fcfg = omegaconf.OmegaConf.create({"use_affinity": False})
    esm1 = omegaconf.OmegaConf.create({"seed": 0, "scoring_mode": "binder"})
    esm2 = omegaconf.OmegaConf.create({"seed": 42, "scoring_mode": "binder"})
    fp_base = ab.adaptive_config_fingerprint(
        settings, fcfg, design_config=d1, esmfold2_scoring_config=esm1
    )
    fp_other_yaml = ab.adaptive_config_fingerprint(
        settings, fcfg, design_config=d2, esmfold2_scoring_config=esm1
    )
    fp_other_seed = ab.adaptive_config_fingerprint(
        settings, fcfg, design_config=d1, esmfold2_scoring_config=esm2
    )
    assert fp_base != fp_other_yaml
    assert fp_base != fp_other_seed


def test_resolved_execute_detects_edited_filter_and_filtering_only_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    rec = _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )

    base_flags = [
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "4",
        "--target_passing_designs",
        "4",
        "--max_designs",
        "20",
        "--adaptive_confidence",
        "0.5",
    ]
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags))
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    # 1. --adaptive_budget --reuse --steps filtering --budget 15 works when resolved receipt matches
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--budget", "15", "--steps", "filtering"
        )
    )
    steps_data = yaml.safe_load((out_dir / "steps.yaml").read_text())
    assert [s["name"] for s in steps_data["steps"]] == ["filtering"]
    assert steps_data["adaptive_budget"]["resolved"] is True

    # Restore full resolved manifest via --reuse
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags, "--reuse"))

    # 2. Non-adaptive configure --steps filtering preserves adaptive_budget.json
    cli.configure_command(
        _parse_configure_args(tmp_path, "--moldir", str(moldir), "--steps", "filtering")
    )
    assert (out_dir / ab.ADAPTIVE_BUDGET_FILENAME).is_file()

    # Restore full resolved manifest, then edit config/filtering.yaml threshold
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags, "--reuse"))
    f_yaml = out_dir / "config" / "filtering.yaml"
    f_cfg = omegaconf.OmegaConf.load(f_yaml)
    f_cfg.refolding_rmsd_threshold = 0.5
    omegaconf.OmegaConf.save(f_cfg, f_yaml)

    # 3. Full execute on resolved manifest rejects edited filter config
    with pytest.raises(ValueError, match="no longer match the resolved adaptive_budget"):
        cli.execute_command(
            cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
        )

    # 4. Deliberate execute --steps filtering succeeds even with edited filter AND missing design.yaml!
    (out_dir / "config" / "design.yaml").unlink()
    calls_before = len(rec["calls"])
    cli.execute_command(
        cli.build_parser().parse_args(
            ["execute", str(out_dir), "--no_subprocess", "--steps", "filtering"]
        )
    )
    assert [name for name, _ in rec["calls"][calls_before:]] == ["filtering"]


def test_filter_outdir_interpolation_orphan_metrics_and_mixed_if_layout(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "interp"
    raw_dir, design_dir = _write_minimal_raw_and_analyzed(
        out_dir,
        raw_indices_by_stem={"target": [0, 1, 2, 3]},
        analyzed_counts_by_stem={"target": (4, 2)},
        skip_inverse_folding=False,
    )
    design_yaml = out_dir / "design.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "output": str(raw_dir),
                "diffusion_samples": 1,
                "data": {
                    "cfg": {
                        "yaml_path": [str(tmp_path / "target.yaml")],
                        "multiplicity": 4,
                        "diffusion_samples": 1,
                    }
                },
            }
        ),
        design_yaml,
    )
    # design_dir uses ${outdir} interpolation -> must resolve against real outdir before tmp_dir override
    filter_yaml = out_dir / "filtering.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {
                "_target_": "boltzgen.task.filter.filter.Filter",
                "design_dir": "${outdir}/intermediate_designs_inverse_folded",
                "outdir": str(out_dir),
                "use_affinity": True,
                "from_inverse_folded": True,
                "filter_designfolding": False,
                "filter_cysteine": False,
            }
        ),
        filter_yaml,
    )
    plan = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_dir,
        adaptive_meta={
            "pilot_designs": 4,
            "target_passing_designs": 4,
            "min_designs": 4,
            "max_designs": 20,
            "confidence": 0.5,
        },
        design_config_path=design_yaml,
        filter_config_path=filter_yaml,
    )
    assert plan.selected_num_designs == 8

    # Deleting one structure file while keeping its CSV row triggers orphan-metrics check
    (design_dir / "target_3.cif").unlink()
    with pytest.raises(RuntimeError, match="structure files are missing on disk"):
        ab.evaluate_pilot_and_plan_budget(
            output_dir=out_dir,
            adaptive_meta={
                "pilot_designs": 4,
                "target_passing_designs": 4,
                "min_designs": 4,
                "max_designs": 20,
                "confidence": 0.5,
            },
            design_config_path=design_yaml,
            filter_config_path=filter_yaml,
        )

    # Mixed inverse-fold multiplicity layout (unsuffixed target_0 alongside seq_mult=2) is rejected
    if_yaml = out_dir / "inverse_folding.yaml"
    omegaconf.OmegaConf.save(
        omegaconf.OmegaConf.create(
            {"output": str(design_dir), "data": {"cfg": {"multiplicity": 2}}}
        ),
        if_yaml,
    )
    with pytest.raises(ValueError, match="Incompatible or orphan inverse-folded outputs"):
        ab.evaluate_pilot_and_plan_budget(
            output_dir=out_dir,
            adaptive_meta={
                "pilot_designs": 4,
                "target_passing_designs": 4,
                "min_designs": 4,
                "max_designs": 20,
                "confidence": 0.5,
            },
            design_config_path=design_yaml,
            filter_config_path=filter_yaml,
            inverse_folding_config_path=if_yaml,
        )


def test_backward_compat_parser_num_designs_default_and_filtering_only_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)

    # Default parser preserves num_designs == 10000 for external callers
    parsed_default = cli.build_parser().parse_args(
        ["run", str(tmp_path / "t.yaml"), "--output", str(tmp_path / "out")]
    )
    assert parsed_default.num_designs == 10000

    # Explicit --num_designs 10000 with --adaptive_budget is still rejected
    parsed_conflict = _parse_configure_args(
        tmp_path, "--adaptive_budget", "--num_designs", "10000"
    )
    with pytest.raises(ValueError, match="cannot be combined with --num_designs"):
        cli.BinderDesignPipeline(parsed_conflict, tmp_path)

    # Non-adaptive --steps filtering --num_designs 0 remains accepted
    parsed_filter_zero = _parse_configure_args(
        tmp_path, "--steps", "filtering", "--num_designs", "0"
    )
    pipeline = cli.BinderDesignPipeline(parsed_filter_zero, tmp_path)
    pipeline.filter_steps(["filtering"])
    assert [s.name for s in pipeline.steps] == ["filtering"]


def test_pilot_one_to_stage2_multi_seq_layout_and_real_generated_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from boltzgen.task.predict.data_from_generated import (
        DataConfig,
        FromGeneratedDataModule,
    )

    # Pilot=1 writes raw target.cif; IF (seq_mult=2) writes target_0.cif, target_1.cif.
    # Stage 2 expands to 4 -> writes raw target_1..target_3.cif; IF writes target_1_0..target_3_1.
    raw_dir = tmp_path / "intermediate_designs"
    if_dir = tmp_path / "intermediate_designs_inverse_folded"
    raw_dir.mkdir()
    if_dir.mkdir()
    for name in ("target", "target_1", "target_2", "target_3"):
        (raw_dir / f"{name}.cif").write_text(f"raw {name}")
        np.savez(raw_dir / f"{name}.npz", design_mask=np.ones(4))
    for name in (
        "target_0",
        "target_1",
        "target_1_0",
        "target_1_1",
        "target_2_0",
        "target_2_1",
        "target_3_0",
        "target_3_1",
    ):
        (if_dir / f"{name}.cif").write_text(f"if {name}")
        np.savez(if_dir / f"{name}.npz", design_mask=np.ones(4))

    # Must NOT falsely reject target_1 (seq 1 of pilot backbone 'target')
    ab.validate_existing_inverse_fold_layout(
        raw_design_dir=raw_dir,
        if_design_dir=if_dir,
        yaml_paths=[str(tmp_path / "target.yaml")],
        sequences_per_backbone=2,
    )

    # Real FromGeneratedDataModule skips completed Stage-1 IF outputs and schedules only new ones
    (if_dir / "target_3_0.cif").unlink()
    (if_dir / "target_3_0.npz").unlink()
    monkeypatch.setattr(
        "boltzgen.task.predict.data_from_generated.load_canonicals", lambda moldir: {}
    )
    dm = FromGeneratedDataModule(
        cfg=DataConfig(
            tokenizer=None,
            featurizer=None,
            moldir=str(tmp_path),
            num_targets=100,
            samples_per_target=100,
            batch_size=1,
            num_workers=0,
            pin_memory=False,
            multiplicity=2,
            inverse_fold=True,
        ),
        design_dir=str(raw_dir),
        output_dir=str(if_dir),
        skip_existing=True,
        skip_existing_kind="inverse_fold",
    )
    remaining_stems = sorted(p.stem for p in dm.predict_set.generated_paths)
    assert remaining_stems == ["target_3"]


# ---------------------------------------------------------------------------
# Pass-2 deep-review regression tests
# ---------------------------------------------------------------------------


def test_sparse_reuse_cap_failed_pilot_at_cap_and_satisfied_hole_min_designs(
    tmp_path: Path,
) -> None:
    def _make_configs(out_dir: Path, raw_dir: Path, design_dir: Path, bs: int, mult: int):
        d_yaml = out_dir / "design.yaml"
        omegaconf.OmegaConf.save(
            omegaconf.OmegaConf.create(
                {
                    "output": str(raw_dir),
                    "diffusion_samples": bs,
                    "data": {
                        "cfg": {
                            "yaml_path": [str(tmp_path / "target.yaml")],
                            "multiplicity": mult,
                            "diffusion_samples": bs,
                        }
                    },
                }
            ),
            d_yaml,
        )
        f_yaml = out_dir / "filtering.yaml"
        omegaconf.OmegaConf.save(
            omegaconf.OmegaConf.create(
                {
                    "_target_": "boltzgen.task.filter.filter.Filter",
                    "design_dir": str(design_dir),
                    "outdir": str(out_dir),
                    "use_affinity": True,
                    "from_inverse_folded": False,
                    "filter_designfolding": False,
                    "filter_cysteine": False,
                }
            ),
            f_yaml,
        )
        return d_yaml, f_yaml

    # 1. Sparse reuse {0, 1, 4} with pilot=2, max=4, bs=1 -> clamps to 3 batches (final {0,1,2,4}, 4 <= 4)
    out_sparse = tmp_path / "sparse"
    raw_s, des_s = _write_minimal_raw_and_analyzed(
        out_sparse,
        raw_indices_by_stem={"target": [0, 1, 4]},
        analyzed_counts_by_stem={"target": (3, 1)},
    )
    d_s, f_s = _make_configs(out_sparse, raw_s, des_s, bs=1, mult=2)
    plan_s = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_sparse,
        adaptive_meta={
            "pilot_designs": 2,
            "target_passing_designs": 4,
            "min_designs": 2,
            "max_designs": 4,
            "confidence": 0.5,
        },
        design_config_path=d_s,
        filter_config_path=f_s,
    )
    assert plan_s.target_batches == 3
    assert plan_s.additional_batches == 1
    assert plan_s.effective_total_designs == 4
    assert plan_s.capped_at_max is True
    assert len({0, 1, 4} | set(range(plan_s.target_batches))) == 4

    # 2. Failed pilot batch at cap {0, 1, 3} with pilot=4, max=4, bs=1 -> zero Stage-2 batches
    out_cap = tmp_path / "pilot_at_cap"
    raw_c, des_c = _write_minimal_raw_and_analyzed(
        out_cap,
        raw_indices_by_stem={"target": [0, 1, 3]},
        analyzed_counts_by_stem={"target": (3, 1)},
    )
    d_c, f_c = _make_configs(out_cap, raw_c, des_c, bs=1, mult=4)
    plan_c = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_cap,
        adaptive_meta={
            "pilot_designs": 4,
            "target_passing_designs": 4,
            "min_designs": 4,
            "max_designs": 4,
            "confidence": 0.5,
        },
        design_config_path=d_c,
        filter_config_path=f_c,
    )
    assert plan_c.needs_expansion is False
    assert plan_c.additional_batches == 0
    assert plan_c.target_batches == 4

    # 3. Already satisfied with a hole at index 15 (99/100 on disk, 60 pass >= 50) -> honors min_designs=100
    out_hole = tmp_path / "satisfied_hole"
    indices_99 = [i for i in range(100) if i != 15]
    raw_h, des_h = _write_minimal_raw_and_analyzed(
        out_hole,
        raw_indices_by_stem={"target": indices_99},
        analyzed_counts_by_stem={"target": (99, 60)},
    )
    d_h, f_h = _make_configs(out_hole, raw_h, des_h, bs=10, mult=10)
    plan_h = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_hole,
        adaptive_meta={
            "pilot_designs": 100,
            "target_passing_designs": 50,
            "min_designs": 100,
            "max_designs": 1000,
            "confidence": 0.95,
        },
        design_config_path=d_h,
        filter_config_path=f_h,
    )
    assert plan_h.needs_expansion is False
    assert plan_h.target_batches == 10
    assert plan_h.selected_num_designs == 100
    assert plan_h.effective_total_designs == 100
    summary = ab.format_adaptive_summary(plan_h, out_hole / ab.ADAPTIVE_BUDGET_FILENAME)
    assert "pilot pool (100 designs) already meets target (100 designs" in summary


def test_pass2_disallowed_suffixes_skip_offset_and_two_layer_ambiguous_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)

    # Custom writer.file_suffix and data.cfg.skip_offset are rejected under --adaptive_budget
    for step, override, pattern in [
        ("design", "writer.file_suffix=_run", "writer.file_suffix"),
        ("inverse_folding", "writer.file_suffix=_if", "writer.file_suffix"),
        ("design", "data.cfg.skip_offset=-1", "skip_offset"),
    ]:
        args = _parse_configure_args(
            tmp_path, "--adaptive_budget", "--config", step, override
        )
        with pytest.raises(ValueError, match=pattern):
            cli.BinderDesignPipeline(args, tmp_path)

    # Two-layer ambiguous stems (binder.yml + binder_0_1.yml) are rejected
    cfg = omegaconf.OmegaConf.create(
        {
            "diffusion_samples": 1,
            "data": {
                "cfg": {
                    "yaml_path": ["binder.yml", "binder_0_1.yml"],
                    "multiplicity": 2,
                }
            },
        }
    )
    with pytest.raises(ValueError, match="Ambiguous design specification stems"):
        ab.validate_adaptive_design_config(
            cfg, ab.AdaptiveBudgetSettings(pilot_designs=2, min_designs=2, max_designs=10)
        )


def test_pass2_reuse_artifact_provenance_and_canonical_fingerprint_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    spec_path = tmp_path / "target.yaml"
    spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 50\n")
    _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )

    base_flags = [
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "4",
        "--target_passing_designs",
        "4",
        "--max_designs",
        "20",
        "--adaptive_confidence",
        "0.5",
    ]
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags))
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    # 1. Editing target.yaml content (same filename) then --reuse MUST be rejected
    spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 80\n")
    with pytest.raises(ValueError, match="Cannot --reuse existing adaptive outputs"):
        cli.configure_command(_parse_configure_args(tmp_path, *base_flags, "--reuse"))

    # Restore target.yaml
    spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 50\n")

    # 2. Switching design checkpoint on --reuse MUST be rejected
    other_ckpt = tmp_path / "other.ckpt"
    other_ckpt.touch()
    with pytest.raises(ValueError, match="Cannot --reuse existing adaptive outputs"):
        cli.configure_command(
            _parse_configure_args(
                tmp_path, *base_flags, "--reuse", "--design_checkpoints", str(other_ckpt)
            )
        )

    # 3. Changing folding.sampling_steps or analysis.delta_sasa_refolded MUST change fingerprint and reject stale reuse
    with pytest.raises(ValueError, match="Cannot --reuse existing adaptive outputs"):
        cli.configure_command(
            _parse_configure_args(
                tmp_path, *base_flags, "--reuse", "--config", "folding", "sampling_steps=88"
            )
        )
    with pytest.raises(ValueError, match="Cannot --reuse existing adaptive outputs"):
        cli.configure_command(
            _parse_configure_args(
                tmp_path,
                *base_flags,
                "--reuse",
                "--config",
                "analysis",
                "delta_sasa_refolded=false",
            )
        )

    # 4. Changing only hard filter / target_passing_designs on --reuse remains allowed
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--refolding_rmsd_threshold", "2.0"
        )
    )
    assert yaml.safe_load((out_dir / "steps.yaml").read_text())["adaptive_budget"]["resolved"] is False

    # 5. Canonical fingerprint covers esmfold2 source_context_dir, folding sampling_steps, analysis flags
    settings = ab.AdaptiveBudgetSettings(pilot_designs=10, min_designs=10, max_designs=100)
    d_cfg = omegaconf.OmegaConf.create(
        {"diffusion_samples": 1, "data": {"cfg": {"yaml_path": [str(spec_path)]}}}
    )
    f_cfg = omegaconf.OmegaConf.create({"use_affinity": False})
    fold_a = omegaconf.OmegaConf.create({"sampling_steps": 200})
    fold_b = omegaconf.OmegaConf.create({"sampling_steps": 88})
    esm_a = omegaconf.OmegaConf.create({"seed": 0, "source_context_dir": None})
    esm_b = omegaconf.OmegaConf.create({"seed": 0, "source_context_dir": "/tmp/ctx"})
    ana_a = omegaconf.OmegaConf.create({"delta_sasa_refolded": True})
    ana_b = omegaconf.OmegaConf.create({"delta_sasa_refolded": False})

    fp0 = ab.adaptive_config_fingerprint(
        settings,
        f_cfg,
        design_config=d_cfg,
        folding_config=fold_a,
        esmfold2_scoring_config=esm_a,
        analysis_config=ana_a,
    )
    assert fp0 != ab.adaptive_config_fingerprint(
        settings,
        f_cfg,
        design_config=d_cfg,
        folding_config=fold_b,
        esmfold2_scoring_config=esm_a,
        analysis_config=ana_a,
    )
    assert fp0 != ab.adaptive_config_fingerprint(
        settings,
        f_cfg,
        design_config=d_cfg,
        folding_config=fold_a,
        esmfold2_scoring_config=esm_b,
        analysis_config=ana_a,
    )
    assert fp0 != ab.adaptive_config_fingerprint(
        settings,
        f_cfg,
        design_config=d_cfg,
        folding_config=fold_a,
        esmfold2_scoring_config=esm_a,
        analysis_config=ana_b,
    )


def test_pass2_partial_steps_transitions_and_resolved_managed_reuse_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    rec = _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )
    base_flags = [
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "4",
        "--target_passing_designs",
        "4",
        "--max_designs",
        "20",
        "--adaptive_confidence",
        "0.5",
    ]
    cli.configure_command(_parse_configure_args(tmp_path, *base_flags))
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    # 1. Partial --steps containing 'design' is rejected BEFORE mutating config/ or steps.yaml
    steps_before = (out_dir / "steps.yaml").read_text()
    with pytest.raises(ValueError, match="whenever 'design' is configured"):
        cli.configure_command(
            _parse_configure_args(
                tmp_path, *base_flags, "--reuse", "--steps", "design"
            )
        )
    assert (out_dir / "steps.yaml").read_text() == steps_before

    # 2. Editing config/stage2/design.yaml skip_existing=false is rejected on resolved execute
    s2_design = out_dir / "config" / ab.ADAPTIVE_STAGE2_SUBDIR / "design.yaml"
    dcfg = omegaconf.OmegaConf.load(s2_design)
    dcfg.data.cfg.skip_existing = False
    omegaconf.OmegaConf.save(dcfg, s2_design)
    with pytest.raises(ValueError, match=r"must keep data\.cfg\.skip_existing=true"):
        cli.execute_command(
            cli.build_parser().parse_args(
                ["execute", str(out_dir), "--no_subprocess", "--steps", "design"]
            )
        )
    dcfg.data.cfg.skip_existing = True
    omegaconf.OmegaConf.save(dcfg, s2_design)

    # Editing config/stage2/folding.yaml skip_existing=false is also rejected
    s2_fold = out_dir / "config" / ab.ADAPTIVE_STAGE2_SUBDIR / "folding.yaml"
    fcfg = omegaconf.OmegaConf.load(s2_fold)
    fcfg.data.skip_existing = False
    omegaconf.OmegaConf.save(fcfg, s2_fold)
    with pytest.raises(ValueError, match=r"must keep data\.skip_existing=true"):
        cli.execute_command(
            cli.build_parser().parse_args(
                ["execute", str(out_dir), "--no_subprocess", "--steps", "folding"]
            )
        )
    fcfg.data.skip_existing = True
    omegaconf.OmegaConf.save(fcfg, s2_fold)

    # 3. Repeated --adaptive_budget --reuse --steps filtering succeeds multiple times in a row!
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--budget", "15", "--steps", "filtering"
        )
    )
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--budget", "25", "--steps", "filtering"
        )
    )
    calls_before = len(rec["calls"])
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )
    assert [name for name, _ in rec["calls"][calls_before:]] == ["filtering"]

    # 4. Non-adaptive --steps filtering followed by adaptive --reuse --steps filtering succeeds!
    cli.configure_command(
        _parse_configure_args(tmp_path, "--moldir", str(moldir), "--steps", "filtering")
    )
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_flags, "--reuse", "--budget", "10", "--steps", "filtering"
        )
    )

    # 5. Adaptive --reuse --steps filtering with changed hard filter threshold is rejected
    with pytest.raises(
        ValueError, match=r"when no matching resolved adaptive_budget\.json exists"
    ):
        cli.configure_command(
            _parse_configure_args(
                tmp_path,
                *base_flags,
                "--reuse",
                "--refolding_rmsd_threshold",
                "1.5",
                "--steps",
                "filtering",
            )
        )


def test_pass2_orphan_if_file_without_raw_parent_and_non_adaptive_zero_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)

    # 1. Orphan inverse-folded structure target_99_1.cif with no raw parent target_99 is rejected
    raw_dir = tmp_path / "intermediate_designs"
    if_dir = tmp_path / "intermediate_designs_inverse_folded"
    raw_dir.mkdir()
    if_dir.mkdir()
    for i in range(4):
        (raw_dir / f"target_{i}.cif").write_text(f"raw {i}")
        np.savez(raw_dir / f"target_{i}.npz", design_mask=np.ones(4))
        (if_dir / f"target_{i}.cif").write_text(f"if {i}")
        np.savez(if_dir / f"target_{i}.npz", design_mask=np.ones(4))
    (if_dir / "target_99_1.cif").write_text("stale orphan")
    np.savez(if_dir / "target_99_1.npz", design_mask=np.ones(4))

    with pytest.raises(ValueError, match="Incompatible or orphan inverse-folded outputs"):
        ab.validate_existing_inverse_fold_layout(
            raw_design_dir=raw_dir,
            if_design_dir=if_dir,
            yaml_paths=[str(tmp_path / "target.yaml")],
            sequences_per_backbone=1,
        )

    # 2. Non-adaptive --num_designs 0 --reuse (with design enabled) preserves baseline behavior
    args_zero = _parse_configure_args(tmp_path, "--num_designs", "0", "--reuse")
    pipeline = cli.BinderDesignPipeline(args_zero, tmp_path)
    assert pipeline.num_batches == 0
    design_cfg = next(s for s in pipeline.steps if s.name == "design").get_config()
    assert design_cfg.data.cfg.multiplicity == 0


def test_filter_fingerprint_metrics_match_real_filter_across_all_protocols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hydra

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)

    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()
    for protocol in cli.protocol_configs:
        out_dir = tmp_path / f"proto_{protocol}"
        args = cli.build_parser().parse_args(
            [
                "configure",
                str(tmp_path / "target.yaml"),
                "--output",
                str(out_dir),
                "--protocol",
                protocol,
                "--design_checkpoints",
                str(ckpt),
                "--inverse_fold_checkpoint",
                str(ckpt),
                "--solublempnn_checkpoint",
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
                "4",
            ]
        )
        pipeline = cli.BinderDesignPipeline(args, tmp_path)
        filter_cfg = pipeline.filtering_step.get_config()
        fp_state = ab._normalized_filter_fingerprint_state(filter_cfg)
        real_filter = hydra.utils.instantiate(filter_cfg, outdir=str(out_dir))
        real_metrics = {str(k): float(v) for k, v in real_filter.metrics.items()}
        assert fp_state["metrics"] == real_metrics, f"Mismatch for protocol {protocol}"


# ---------------------------------------------------------------------------
# Pass-3 deep-review regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_mult", [10, 11, 101])
def test_pass3_inverse_fold_layout_accepts_zero_padded_multiplicity(
    tmp_path: Path, seq_mult: int
) -> None:
    raw_dir = tmp_path / "intermediate_designs"
    if_dir = tmp_path / "intermediate_designs_inverse_folded"
    raw_dir.mkdir()
    if_dir.mkdir()
    num_digits = len(str(seq_mult - 1))
    for i in range(2):
        (raw_dir / f"target_{i}.cif").write_text(f"raw {i}")
        np.savez(raw_dir / f"target_{i}.npz", design_mask=np.ones(4))
        for s in range(seq_mult):
            name = f"target_{i}_{s:0{num_digits}d}"
            (if_dir / f"{name}.cif").write_text(f"if {name}")
            np.savez(if_dir / f"{name}.npz", design_mask=np.ones(4))

    ab.validate_existing_inverse_fold_layout(
        raw_design_dir=raw_dir,
        if_design_dir=if_dir,
        yaml_paths=[str(tmp_path / "target.yaml")],
        sequences_per_backbone=seq_mult,
    )

    # Unpadded stale file must be rejected when num_digits >= 2
    if num_digits >= 2:
        (if_dir / "target_0_0.cif").write_text("stale unpadded")
        with pytest.raises(ValueError, match="Incompatible or orphan inverse-folded outputs"):
            ab.validate_existing_inverse_fold_layout(
                raw_design_dir=raw_dir,
                if_design_dir=if_dir,
                yaml_paths=[str(tmp_path / "target.yaml")],
                sequences_per_backbone=seq_mult,
            )


def test_pass3_sparse_replay_infeasible_schedules_and_pilot_sparse_cap(
    tmp_path: Path,
) -> None:
    def _make_cfg(
        out_dir: Path, raw_dir: Path, design_dir: Path, yamls: list[Path], bs: int, mult: int
    ) -> tuple[Path, Path]:
        d_yaml = out_dir / "design.yaml"
        omegaconf.OmegaConf.save(
            omegaconf.OmegaConf.create(
                {
                    "output": str(raw_dir),
                    "diffusion_samples": bs,
                    "data": {
                        "cfg": {
                            "yaml_path": [str(p) for p in yamls],
                            "multiplicity": mult,
                            "diffusion_samples": bs,
                        }
                    },
                }
            ),
            d_yaml,
        )
        f_yaml = out_dir / "filtering.yaml"
        omegaconf.OmegaConf.save(
            omegaconf.OmegaConf.create(
                {
                    "_target_": "boltzgen.task.filter.filter.Filter",
                    "design_dir": str(design_dir),
                    "outdir": str(out_dir),
                    "use_affinity": True,
                    "from_inverse_folded": False,
                    "filter_designfolding": False,
                    "filter_cysteine": False,
                }
            ),
            f_yaml,
        )
        return d_yaml, f_yaml

    # 1. Satisfied sparse pool {0, 1, 3, 4} (pilot=2, min=3, max=4, bs=1) clamps replay multiplicity to 2
    out_replay = tmp_path / "replay_full"
    raw_r, des_r = _write_minimal_raw_and_analyzed(
        out_replay,
        raw_indices_by_stem={"target": [0, 1, 3, 4]},
        analyzed_counts_by_stem={"target": (4, 2)},
    )
    d_r, f_r = _make_cfg(out_replay, raw_r, des_r, [tmp_path / "target.yaml"], bs=1, mult=2)
    plan_r = ab.evaluate_pilot_and_plan_budget(
        output_dir=out_replay,
        adaptive_meta={
            "pilot_designs": 2,
            "target_passing_designs": 1,
            "min_designs": 3,
            "max_designs": 4,
            "confidence": 0.5,
        },
        design_config_path=d_r,
        filter_config_path=f_r,
    )
    assert plan_r.needs_expansion is False
    assert plan_r.target_batches == 2
    assert plan_r.effective_total_designs == 4
    assert _completed_sample_prefix([str(tmp_path / "target.yaml")], raw_r, 2, 1) == 2

    # 2. Infeasible sparse pool {1, 2, 3} with max=3, bs=1 raises instead of writing target_batches=0
    out_zero = tmp_path / "zero_batches"
    raw_z, des_z = _write_minimal_raw_and_analyzed(
        out_zero,
        raw_indices_by_stem={"target": [1, 2, 3]},
        analyzed_counts_by_stem={"target": (3, 1)},
    )
    d_z, f_z = _make_cfg(out_zero, raw_z, des_z, [tmp_path / "target.yaml"], bs=1, mult=2)
    with pytest.raises(ValueError, match="Cannot schedule a shared adaptive batch count"):
        ab.evaluate_pilot_and_plan_budget(
            output_dir=out_zero,
            adaptive_meta={
                "pilot_designs": 2,
                "target_passing_designs": 3,
                "min_designs": 2,
                "max_designs": 3,
                "confidence": 0.5,
            },
            design_config_path=d_z,
            filter_config_path=f_z,
        )

    # 3. Multi-target sparse conflict (target_a={0,1,3,4}, target_b={0,1}, min=4, max=4) raises explicitly
    out_mt = tmp_path / "add_second_full"
    raw_m, des_m = _write_minimal_raw_and_analyzed(
        out_mt,
        raw_indices_by_stem={"target_a": [0, 1, 3, 4], "target_b": [0, 1]},
        analyzed_counts_by_stem={"target_a": (4, 2), "target_b": (2, 1)},
    )
    d_m, f_m = _make_cfg(
        out_mt,
        raw_m,
        des_m,
        [tmp_path / "target_a.yaml", tmp_path / "target_b.yaml"],
        bs=1,
        mult=2,
    )
    with pytest.raises(ValueError, match="Cannot schedule a shared adaptive batch count"):
        ab.evaluate_pilot_and_plan_budget(
            output_dir=out_mt,
            adaptive_meta={
                "pilot_designs": 2,
                "target_passing_designs": 4,
                "min_designs": 4,
                "max_designs": 4,
                "confidence": 0.5,
            },
            design_config_path=d_m,
            filter_config_path=f_m,
        )

    # 4. Pilot sparse cap check rejects {0, 2, 3, 4} with pilot=2, max=4 BEFORE Stage 1 runs
    out_over = tmp_path / "over_pilot_full"
    raw_o, _ = _write_minimal_raw_and_analyzed(
        out_over,
        raw_indices_by_stem={"target": [0, 2, 3, 4]},
        analyzed_counts_by_stem={"target": (4, 1)},
    )
    d_o = omegaconf.OmegaConf.create(
        {
            "output": str(raw_o),
            "diffusion_samples": 1,
            "data": {"cfg": {"yaml_path": [str(tmp_path / "target.yaml")], "multiplicity": 2}},
        }
    )
    with pytest.raises(ValueError, match=r"would produce 5 total designs, exceeding --max_designs \(4\)"):
        ab.validate_pilot_sparse_cap(
            d_o,
            ab.AdaptiveBudgetSettings(
                pilot_designs=2, target_passing_designs=4, min_designs=2, max_designs=4
            ),
        )

    # 5. Binary-search sparse cap scales to max_designs=60000 cleanly
    sparse_big = sorted(set(range(60000)) - {10})
    k = ab._largest_feasible_batches(
        {"t": sparse_big},
        ["t"],
        upper_batches=60000,
        diffusion_batch_size=1,
        max_designs=60000,
    )
    assert k == 60000


def test_pass3_partial_reuse_layout_batch_size_and_step_tamper_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    spec_path = tmp_path / "target.yaml"
    spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 50\n")
    _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )

    # 1. Resolved run with pilot=100, max=100, explicit diffusion_batch_size=1
    base_100 = [
        "--moldir",
        str(moldir),
        "--adaptive_budget",
        "--pilot_designs",
        "100",
        "--target_passing_designs",
        "10",
        "--max_designs",
        "100",
        "--adaptive_confidence",
        "0.5",
    ]
    cli.configure_command(
        _parse_configure_args(tmp_path, *base_100, "--diffusion_batch_size", "1")
    )
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    # Omitting --diffusion_batch_size on --reuse --steps filtering STILL matches saved_bs=1 (100 batches <= 100/1)
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_100, "--reuse", "--budget", "15", "--steps", "filtering"
        )
    )
    assert yaml.safe_load((out_dir / "steps.yaml").read_text())["adaptive_budget"]["resolved"] is True

    # Explicitly passing mismatched --diffusion_batch_size 10 is rejected
    with pytest.raises(
        ValueError, match=r"when no matching resolved adaptive_budget\.json exists"
    ):
        cli.configure_command(
            _parse_configure_args(
                tmp_path,
                *base_100,
                "--diffusion_batch_size",
                "10",
                "--reuse",
                "--steps",
                "filtering",
            )
        )

    # 2. Partial reuse validates inverse-fold layout (catches orphan sibling target_00_1)
    if_dir = out_dir / "intermediate_designs_inverse_folded"
    (if_dir / "target_00_1.cif").write_text("orphan sibling")
    np.savez(if_dir / "target_00_1.npz", design_mask=np.ones(4))
    with pytest.raises(ValueError, match="Incompatible or orphan inverse-folded outputs"):
        cli.configure_command(
            _parse_configure_args(
                tmp_path, *base_100, "--reuse", "--steps", "analysis", "filtering"
            )
        )
    (if_dir / "target_00_1.cif").unlink()
    (if_dir / "target_00_1.npz").unlink()

    # 3. Restore full resolved manifest and test resolved step tampering + skip_existing_kind
    cli.configure_command(
        _parse_configure_args(
            tmp_path, *base_100, "--diffusion_batch_size", "1", "--reuse"
        )
    )

    # Tampering inverse_folding multiplicity on resolved execute --steps inverse_folding is rejected
    if_yaml = out_dir / "config" / "inverse_folding.yaml"
    if_cfg = omegaconf.OmegaConf.load(if_yaml)
    if_cfg.data.cfg.multiplicity = 2
    omegaconf.OmegaConf.save(if_cfg, if_yaml)
    with pytest.raises(ValueError, match="Saved configuration for 'inverse_folding'"):
        cli.execute_command(
            cli.build_parser().parse_args(
                ["execute", str(out_dir), "--no_subprocess", "--steps", "inverse_folding"]
            )
        )
    if_cfg.data.cfg.multiplicity = 1
    omegaconf.OmegaConf.save(if_cfg, if_yaml)

    # Tampering design_folding skip_existing_kind is rejected
    df_yaml = out_dir / "config" / "design_folding.yaml"
    df_cfg = omegaconf.OmegaConf.load(df_yaml)
    df_cfg.data.skip_existing_kind = "folded"
    omegaconf.OmegaConf.save(df_cfg, df_yaml)
    with pytest.raises(ValueError, match=r"must keep data\.skip_existing_kind='design_folded'"):
        cli.execute_command(
            cli.build_parser().parse_args(
                ["execute", str(out_dir), "--no_subprocess", "--steps", "design_folding"]
            )
        )
    df_cfg.data.skip_existing_kind = "design_folded"
    omegaconf.OmegaConf.save(df_cfg, df_yaml)

    # 4. Reconfigure --reuse for budget re-estimation, then edit target.yaml BEFORE execute -> rejected!
    cli.configure_command(
        _parse_configure_args(
            tmp_path,
            *base_100,
            "--diffusion_batch_size",
            "1",
            "--reuse",
            "--refolding_rmsd_threshold",
            "2.0",
        )
    )
    spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 99\n")
    with pytest.raises(ValueError, match="Cannot --reuse existing adaptive outputs"):
        cli.execute_command(
            cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
        )
    spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 50\n")


def test_pass3_reuse_rejects_dropping_target_whose_outputs_remain_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()
    spec_a = tmp_path / "target_a.yaml"
    spec_b = tmp_path / "target_b.yaml"
    spec_a.write_text("a: 1\n")
    spec_b.write_text("b: 1\n")

    _make_stub_pipeline_executor(
        monkeypatch,
        pass_pattern_by_stem={"target_a": [True, False], "target_b": [True, False]},
        use_esmfold2=False,
    )

    def _run_cfg(specs: list[Path], *extra: str):
        args = cli.build_parser().parse_args(
            [
                "configure",
                *[str(s) for s in specs],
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
                "4",
                "--target_passing_designs",
                "2",
                "--max_designs",
                "10",
                "--adaptive_confidence",
                "0.5",
                *extra,
            ]
        )
        cli.configure_command(args)

    _run_cfg([spec_a, spec_b])
    out_dir = tmp_path / "out"
    cli.execute_command(
        cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
    )

    # Dropping target_b during --reuse while target_b's outputs remain on disk is rejected
    with pytest.raises(ValueError, match="dropped design_spec"):
        _run_cfg([spec_a], "--reuse")


def test_pass4_resolved_sparse_cap_dropped_symlink_if_and_stage2_skip_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli, "load_canonicals", lambda moldir: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda args, moldir, mols: None)
    monkeypatch.setattr(cli, "_query_nvidia_gpus", list)

    moldir = tmp_path / "mols"
    moldir.mkdir()
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()

    # 1. --config design_folding data.skip_existing_kind=folded is rejected at configure time
    with pytest.raises(ValueError, match="skip_existing_kind"):
        cli.BinderDesignPipeline(
            _parse_configure_args(
                tmp_path,
                "--adaptive_budget",
                "--config",
                "design_folding",
                "data.skip_existing_kind=folded",
            ),
            tmp_path,
        )

    # 2. Editing config/design_folding.yaml skip_existing_kind before initial Stage-2 fails during staging
    _make_stub_pipeline_executor(
        monkeypatch, pass_pattern_by_stem={"target": [True, False]}, use_esmfold2=False
    )
    cli.configure_command(
        _parse_configure_args(
            tmp_path,
            "--moldir",
            str(moldir),
            "--adaptive_budget",
            "--pilot_designs",
            "4",
            "--target_passing_designs",
            "4",
            "--max_designs",
            "10",
            "--adaptive_confidence",
            "0.5",
        )
    )
    out_dir = tmp_path / "out"
    df_yaml = out_dir / "config" / "design_folding.yaml"
    df_cfg = omegaconf.OmegaConf.load(df_yaml)
    df_cfg.data.skip_existing_kind = "folded"
    omegaconf.OmegaConf.save(df_cfg, df_yaml)
    with pytest.raises(ValueError, match=r"must keep data\.skip_existing_kind='design_folded'"):
        cli.execute_command(
            cli.build_parser().parse_args(["execute", str(out_dir), "--no_subprocess"])
        )

    # 3. Resolved execute rejects sparse overflow when on-disk inventory changed to {0, 1, 3, 4} under max=4
    out_r = tmp_path / "out_resolved_sparse"
    raw_r, _ = _write_minimal_raw_and_analyzed(
        out_r,
        raw_indices_by_stem={"target": [0, 1, 3, 4]},
        analyzed_counts_by_stem={"target": (4, 2)},
    )
    d_cfg = omegaconf.OmegaConf.create(
        {
            "output": str(raw_r),
            "diffusion_samples": 1,
            "data": {"cfg": {"yaml_path": [str(tmp_path / "target.yaml")], "multiplicity": 3}},
        }
    )
    with pytest.raises(ValueError, match=r"would produce 5 total designs, exceeding --max_designs \(4\)"):
        ab.validate_design_sparse_cap(
            d_cfg,
            ab.AdaptiveBudgetSettings(
                pilot_designs=2, target_passing_designs=1, min_designs=3, max_designs=4
            ),
        )

    # 4. Dropped target check catches symlinked YAML and downstream-only inverse-fold files
    real_b = tmp_path / "real_b_source.yaml"
    real_b.write_text("b: 1\n")
    link_b = tmp_path / "target_b.yaml"
    link_b.symlink_to(real_b)
    spec_a = tmp_path / "target_a.yaml"
    spec_a.write_text("a: 1\n")

    out_drop = tmp_path / "out_drop"
    (out_drop / "intermediate_designs").mkdir(parents=True)
    (out_drop / "intermediate_designs_inverse_folded").mkdir(parents=True)
    (out_drop / "intermediate_designs" / "target_a_0.cif").write_text("a")
    (out_drop / "intermediate_designs" / "target_a_0.npz").write_text("a")
    # Remove target_b raw files but leave inverse-folded target_b_0.cif behind
    (out_drop / "intermediate_designs_inverse_folded" / "target_b_0.cif").write_text("b")

    prev_inputs = {
        "design": {
            "data": {
                "cfg": {
                    "yaml_path": ab.normalize_yaml_inputs([spec_a, link_b]),
                }
            }
        }
    }
    new_inputs = {
        "design": {
            "data": {
                "cfg": {
                    "yaml_path": ab.normalize_yaml_inputs([spec_a]),
                }
            }
        }
    }
    with pytest.raises(ValueError, match="dropped design_spec"):
        ab.validate_reuse_artifact_compatibility(
            out_drop,
            new_inputs,
            analysis_skips_existing=False,
            previous_fp_inputs=prev_inputs,
        )
