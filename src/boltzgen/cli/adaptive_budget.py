"""Two-stage pilot-and-expand adaptive sampling budget for BoltzGen."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import NormalDist
import tempfile
from typing import Any, Mapping, Sequence

import hydra
import numpy as np
import omegaconf
import yaml

from boltzgen.task.predict.data_from_yaml import _completed_sample_prefix

DEFAULT_NUM_DESIGNS = 10000
DEFAULT_PILOT_DESIGNS = 1000
DEFAULT_TARGET_PASSING_DESIGNS = 1000
DEFAULT_MAX_DESIGNS = 60000
DEFAULT_ADAPTIVE_CONFIDENCE = 0.95
ADAPTIVE_BUDGET_FILENAME = "adaptive_budget.json"
ADAPTIVE_FILTER_CONFIG_NAME = "adaptive_filter.yaml"

_ADAPTIVE_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("pilot_designs", "--pilot_designs"),
    ("target_passing_designs", "--target_passing_designs"),
    ("min_designs", "--min_designs"),
    ("max_designs", "--max_designs"),
    ("adaptive_confidence", "--adaptive_confidence"),
)

_DISALLOWED_DESIGN_CONFIG_KEYS = frozenset(
    {
        "data.cfg.multiplicity",
        "diffusion_samples",
        "data.cfg.diffusion_samples",
    }
)

_FILTER_FINGERPRINT_KEYS: tuple[str, ...] = (
    "use_affinity",
    "esmfold2_redesign",
    "from_inverse_folded",
    "filter_designfolding",
    "filter_bindingsite",
    "filter_target_aligned",
    "filter_cysteine",
    "filter_biased",
    "refolding_rmsd_threshold",
    "additional_filters",
)

_TRAILING_INDEX_RE = re.compile(r"(?:_\d+)+$")


@dataclass(frozen=True)
class AdaptiveBudgetSettings:
    """Validated user configuration for adaptive sampling budget selection."""

    pilot_designs: int = DEFAULT_PILOT_DESIGNS
    target_passing_designs: int = DEFAULT_TARGET_PASSING_DESIGNS
    min_designs: int = DEFAULT_PILOT_DESIGNS
    max_designs: int = DEFAULT_MAX_DESIGNS
    confidence: float = DEFAULT_ADAPTIVE_CONFIDENCE


@dataclass(frozen=True)
class TargetBudgetEstimate:
    """Per-target pass-rate statistics and resulting adaptive design count."""

    target: str
    pilot_backbones: int
    existing_backbones: int
    analyzed_designs: int
    unique_designs: int
    passing_designs: int
    denominator_designs: int
    effective_trials: float
    raw_pass_rate: float
    lower_pass_rate: float
    remaining_passing_needed: int
    uncapped_num_designs: int
    selected_num_designs: int
    target_batches: int
    effective_total_designs: int
    capped_at_max: bool


@dataclass(frozen=True)
class AdaptiveBudgetPlan:
    """Full adaptive decision across all design specifications in a run."""

    config_fingerprint: str
    settings: AdaptiveBudgetSettings
    pilot_actual_designs: int
    pilot_batches: int
    existing_batches: int
    diffusion_batch_size: int
    sequences_per_backbone: int
    selected_num_designs: int
    target_batches: int
    effective_total_designs: int
    additional_batches: int
    additional_designs: int
    needs_expansion: bool
    capped_at_max: bool
    governing_target: str
    per_target: dict[str, TargetBudgetEstimate]
    filters: list[dict[str, Any]]

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize the adaptive decision to a JSON-compatible dictionary."""
        return {
            "schema_version": 1,
            "status": "resolved",
            "config_fingerprint": self.config_fingerprint,
            "parameters": {
                "pilot_designs": self.settings.pilot_designs,
                "pilot_actual_designs": self.pilot_actual_designs,
                "target_passing_designs": self.settings.target_passing_designs,
                "min_designs": self.settings.min_designs,
                "max_designs": self.settings.max_designs,
                "confidence": self.settings.confidence,
                "diffusion_batch_size": self.diffusion_batch_size,
                "sequences_per_backbone": self.sequences_per_backbone,
            },
            "decision": {
                "selected_num_designs": self.selected_num_designs,
                "target_batches": self.target_batches,
                "effective_total_designs": self.effective_total_designs,
                "pilot_batches": self.pilot_batches,
                "existing_batches": self.existing_batches,
                "additional_batches": self.additional_batches,
                "additional_designs": self.additional_designs,
                "needs_expansion": self.needs_expansion,
                "capped_at_max": self.capped_at_max,
                "governing_target": self.governing_target,
            },
            "per_target": {
                name: asdict(estimate) for name, estimate in self.per_target.items()
            },
            "filters": self.filters,
        }


def resolve_adaptive_budget_settings(
    args: Any,
    user_design_config_args: Sequence[str] = (),
) -> AdaptiveBudgetSettings | None:
    """Validate CLI arguments and return adaptive settings, or None when disabled."""
    enabled = bool(getattr(args, "adaptive_budget", False))
    if not enabled:
        for attr, flag in _ADAPTIVE_ONLY_FLAGS:
            if getattr(args, attr, None) is not None:
                raise ValueError(f"{flag} requires --adaptive_budget")
        return None

    if getattr(args, "num_designs", None) is not None:
        raise ValueError(
            "--adaptive_budget cannot be combined with --num_designs; "
            "use --pilot_designs, --min_designs, and --max_designs instead"
        )
    if getattr(args, "only_inverse_fold", False):
        raise ValueError("--adaptive_budget cannot be combined with --only_inverse_fold")

    for item in user_design_config_args:
        if "=" in item:
            key = item.split("=", 1)[0].strip()
            if key in _DISALLOWED_DESIGN_CONFIG_KEYS:
                raise ValueError(
                    f"--adaptive_budget cannot be combined with '--config design {key}=...'; "
                    "use --pilot_designs, --min_designs, --max_designs, and --diffusion_batch_size instead"
                )

    pilot_raw = getattr(args, "pilot_designs", None)
    target_passing_raw = getattr(args, "target_passing_designs", None)
    min_raw = getattr(args, "min_designs", None)
    max_raw = getattr(args, "max_designs", None)
    confidence_raw = getattr(args, "adaptive_confidence", None)

    pilot_designs = DEFAULT_PILOT_DESIGNS if pilot_raw is None else pilot_raw
    target_passing = (
        DEFAULT_TARGET_PASSING_DESIGNS
        if target_passing_raw is None
        else target_passing_raw
    )
    min_designs = pilot_designs if min_raw is None else min_raw
    max_designs = DEFAULT_MAX_DESIGNS if max_raw is None else max_raw
    confidence = (
        DEFAULT_ADAPTIVE_CONFIDENCE if confidence_raw is None else confidence_raw
    )

    if isinstance(pilot_designs, bool) or not isinstance(pilot_designs, int) or pilot_designs < 1:
        raise ValueError("--pilot_designs must be a positive integer")
    if (
        isinstance(target_passing, bool)
        or not isinstance(target_passing, int)
        or target_passing < 1
    ):
        raise ValueError("--target_passing_designs must be a positive integer")
    if isinstance(min_designs, bool) or not isinstance(min_designs, int) or min_designs < 1:
        raise ValueError("--min_designs must be a positive integer")
    if isinstance(max_designs, bool) or not isinstance(max_designs, int) or max_designs < 1:
        raise ValueError("--max_designs must be a positive integer")
    if min_designs < pilot_designs:
        raise ValueError(
            f"--min_designs ({min_designs}) must be >= --pilot_designs ({pilot_designs})"
        )
    if max_designs < min_designs:
        raise ValueError(
            f"--max_designs ({max_designs}) must be >= --min_designs ({min_designs})"
        )
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not (0.5 <= float(confidence) < 1.0)
    ):
        raise ValueError(
            "--adaptive_confidence must be a finite number in [0.5, 1.0) "
            "(use 0.5 for the raw point estimate or 0.95 for a conservative 95% lower bound)"
        )

    diffusion_batch_size = getattr(args, "diffusion_batch_size", None)
    if diffusion_batch_size is not None and (
        isinstance(diffusion_batch_size, bool)
        or not isinstance(diffusion_batch_size, int)
        or diffusion_batch_size < 1
    ):
        raise ValueError("--diffusion_batch_size must be a positive integer")

    if not getattr(args, "skip_inverse_folding", False):
        if_num = getattr(args, "inverse_fold_num_sequences", 1)
        if isinstance(if_num, bool) or not isinstance(if_num, int) or if_num < 1:
            raise ValueError("--inverse_fold_num_sequences must be a positive integer")

    return AdaptiveBudgetSettings(
        pilot_designs=pilot_designs,
        target_passing_designs=target_passing,
        min_designs=min_designs,
        max_designs=max_designs,
        confidence=float(confidence),
    )


def wilson_lower_bound(
    pass_rate: float, effective_trials: float, confidence: float
) -> float:
    """Compute the one-sided Wilson score lower confidence bound on a pass rate.

    ``confidence=0.5`` corresponds to ``z=0`` (the raw point estimate);
    ``confidence=0.95`` uses the one-sided 95% lower bound (``z ~= 1.6449``).
    """
    if not math.isfinite(effective_trials) or effective_trials <= 0:
        raise ValueError("effective_trials must be finite and positive")
    if not math.isfinite(pass_rate) or not (0.0 <= pass_rate <= 1.0):
        raise ValueError("pass_rate must be finite and in [0.0, 1.0]")
    if not math.isfinite(confidence) or not (0.5 <= confidence < 1.0):
        raise ValueError("confidence must be finite and in [0.5, 1.0)")

    if pass_rate == 0.0:
        return 0.0
    if confidence == 0.5:
        return pass_rate

    z = NormalDist().inv_cdf(confidence)
    z2 = z * z
    n = float(effective_trials)
    denom = 1.0 + z2 / n
    center = (pass_rate + z2 / (2.0 * n)) / denom
    half = (
        z * math.sqrt((pass_rate * (1.0 - pass_rate) + z2 / (4.0 * n)) / n) / denom
    )
    return min(pass_rate, max(0.0, center - half))


def estimate_target_budget(
    *,
    target: str,
    pilot_backbones: int,
    analyzed_designs: int,
    unique_designs: int,
    passing_designs: int,
    settings: AdaptiveBudgetSettings,
    diffusion_batch_size: int,
    sequences_per_backbone: int = 1,
) -> TargetBudgetEstimate:
    """Estimate the required total backbone count for one design target."""
    if pilot_backbones < 1:
        raise ValueError("pilot_backbones must be >= 1")
    if diffusion_batch_size < 1:
        raise ValueError("diffusion_batch_size must be >= 1")
    if sequences_per_backbone < 1:
        raise ValueError("sequences_per_backbone must be >= 1")
    if analyzed_designs < 1:
        raise ValueError(f"Target '{target}' has no analyzed pilot designs")
    if unique_designs < 0 or unique_designs > analyzed_designs:
        raise ValueError("unique_designs must satisfy 0 <= unique_designs <= analyzed_designs")
    if passing_designs < 0 or passing_designs > unique_designs:
        raise ValueError("passing_designs must satisfy 0 <= passing_designs <= unique_designs")

    existing_backbones = max(
        pilot_backbones, math.ceil(analyzed_designs / sequences_per_backbone)
    )
    denominator_designs = max(
        existing_backbones * sequences_per_backbone, analyzed_designs
    )
    raw_pass_rate = passing_designs / denominator_designs
    # Using backbone count as effective_trials is exact when sequences_per_backbone == 1
    # and conservatively accounts for correlation among sibling sequences on one backbone.
    effective_trials = denominator_designs / sequences_per_backbone
    lower_pass_rate = wilson_lower_bound(
        raw_pass_rate, effective_trials, settings.confidence
    )
    remaining_passing_needed = max(0, settings.target_passing_designs - passing_designs)

    if remaining_passing_needed == 0:
        uncapped_num_designs = existing_backbones
        capped_at_max = False
    elif lower_pass_rate <= 0.0:
        uncapped_num_designs = settings.max_designs
        capped_at_max = True
    else:
        additional_slots = math.ceil(remaining_passing_needed / lower_pass_rate)
        additional_backbones = math.ceil(additional_slots / sequences_per_backbone)
        uncapped_num_designs = existing_backbones + additional_backbones
        capped_at_max = uncapped_num_designs > settings.max_designs

    selected_num_designs = min(
        settings.max_designs, max(settings.min_designs, uncapped_num_designs)
    )
    target_batches = math.ceil(selected_num_designs / diffusion_batch_size)
    effective_total_designs = target_batches * diffusion_batch_size

    return TargetBudgetEstimate(
        target=target,
        pilot_backbones=pilot_backbones,
        existing_backbones=existing_backbones,
        analyzed_designs=analyzed_designs,
        unique_designs=unique_designs,
        passing_designs=passing_designs,
        denominator_designs=denominator_designs,
        effective_trials=effective_trials,
        raw_pass_rate=raw_pass_rate,
        lower_pass_rate=lower_pass_rate,
        remaining_passing_needed=remaining_passing_needed,
        uncapped_num_designs=uncapped_num_designs,
        selected_num_designs=selected_num_designs,
        target_batches=target_batches,
        effective_total_designs=effective_total_designs,
        capped_at_max=capped_at_max,
    )


def infer_design_stem(design_id: str, design_stems: Sequence[str]) -> str | None:
    """Map a generated or inverse-folded design ID back to its input YAML stem."""
    stem_set = set(design_stems)
    if design_id in stem_set:
        return design_id
    candidate = _TRAILING_INDEX_RE.sub("", design_id)
    if candidate in stem_set:
        return candidate
    if candidate.endswith("_gen"):
        legacy = _TRAILING_INDEX_RE.sub("", candidate[:-4])
        if legacy in stem_set:
            return legacy
    return None


def adaptive_config_fingerprint(
    settings: AdaptiveBudgetSettings,
    filter_config: omegaconf.DictConfig,
    *,
    design_stems: Sequence[str],
    diffusion_batch_size: int,
    sequences_per_backbone: int,
) -> str:
    """Hash all adaptive and hard-filter settings that govern the sampling budget."""
    resolved = omegaconf.OmegaConf.to_container(filter_config, resolve=True)
    if not isinstance(resolved, dict):
        raise ValueError("Filtering config must resolve to a mapping")
    hard_filter_state = {key: resolved.get(key) for key in _FILTER_FINGERPRINT_KEYS}
    payload = {
        "schema_version": 1,
        "settings": asdict(settings),
        "design_stems": list(design_stems),
        "diffusion_batch_size": diffusion_batch_size,
        "sequences_per_backbone": sequences_per_backbone,
        "hard_filters": hard_filter_state,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_matching_resolved_budget(
    output_dir: Path, expected_fingerprint: str
) -> dict[str, Any] | None:
    """Return a previously resolved adaptive budget receipt when its fingerprint matches."""
    receipt_path = output_dir / ADAPTIVE_BUDGET_FILENAME
    if not receipt_path.is_file():
        return None
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("status") != "resolved":
        return None
    if payload.get("config_fingerprint") != expected_fingerprint:
        return None
    decision = payload.get("decision")
    if not isinstance(decision, dict):
        return None
    selected = decision.get("selected_num_designs")
    if isinstance(selected, bool) or not isinstance(selected, int) or selected < 1:
        return None
    return payload


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _atomic_save_omegaconf(config: omegaconf.DictConfig, path: Path) -> None:
    _atomic_write_text(path, omegaconf.OmegaConf.to_yaml(config))


def _atomic_save_yaml(data: Mapping[str, Any], path: Path) -> None:
    rendered = yaml.safe_dump(dict(data), default_flow_style=False, sort_keys=False)
    _atomic_write_text(path, rendered)


def _extract_yaml_paths(design_config: omegaconf.DictConfig) -> list[str]:
    raw_paths = omegaconf.OmegaConf.select(design_config, "data.cfg.yaml_path")
    if isinstance(raw_paths, (str, Path)):
        return [str(raw_paths)]
    if isinstance(raw_paths, (list, tuple, omegaconf.ListConfig)):
        return [str(p) for p in raw_paths]
    raise ValueError("Design config is missing data.cfg.yaml_path")


def evaluate_pilot_and_plan_budget(
    *,
    output_dir: Path,
    adaptive_meta: Mapping[str, Any],
    design_config_path: Path,
    filter_config_path: Path,
    inverse_folding_config_path: Path | None = None,
) -> AdaptiveBudgetPlan:
    """Evaluate pilot outputs using the exact configured Filter rules and select total budget."""
    design_cfg = omegaconf.OmegaConf.load(design_config_path)
    filter_cfg = omegaconf.OmegaConf.load(filter_config_path)

    yaml_paths = _extract_yaml_paths(design_cfg)
    design_stems = [Path(p).stem for p in yaml_paths]
    if not design_stems:
        raise ValueError("Design config contains no design_spec YAML paths")

    diffusion_batch_size = int(omegaconf.OmegaConf.select(design_cfg, "diffusion_samples"))
    pilot_batches = int(omegaconf.OmegaConf.select(design_cfg, "data.cfg.multiplicity"))
    if diffusion_batch_size < 1 or pilot_batches < 1:
        raise ValueError(
            f"Invalid pilot design configuration: multiplicity={pilot_batches}, "
            f"diffusion_samples={diffusion_batch_size}"
        )
    pilot_actual_designs = pilot_batches * diffusion_batch_size
    if inverse_folding_config_path is not None and inverse_folding_config_path.is_file():
        if_cfg = omegaconf.OmegaConf.load(inverse_folding_config_path)
        sequences_per_backbone = int(
            omegaconf.OmegaConf.select(if_cfg, "data.cfg.multiplicity") or 1
        )
    else:
        sequences_per_backbone = int(adaptive_meta.get("sequences_per_backbone", 1))
    if sequences_per_backbone < 1:
        raise ValueError(
            f"Invalid inverse_folding multiplicity: {sequences_per_backbone}"
        )

    settings = AdaptiveBudgetSettings(
        pilot_designs=int(adaptive_meta["pilot_designs"]),
        target_passing_designs=int(adaptive_meta["target_passing_designs"]),
        min_designs=int(adaptive_meta["min_designs"]),
        max_designs=int(adaptive_meta["max_designs"]),
        confidence=float(adaptive_meta["confidence"]),
    )

    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    try:
        with tempfile.TemporaryDirectory(prefix="boltzgen-adaptive-filter-") as tmp_dir:
            filter_task = hydra.utils.instantiate(filter_cfg, outdir=tmp_dir)
            filter_task.load_dataframe()
            filter_task.filter_df()
            raw_df = filter_task.df_in
            filtered_df = filter_task.df
            resolved_filters = [dict(rule) for rule in filter_task.filters]
    finally:
        random.setstate(py_rng_state)
        np.random.set_state(np_rng_state)

    if "id" not in raw_df.columns or "id" not in filtered_df.columns:
        raise ValueError("Analyzed metrics table must contain an 'id' column")

    raw_stems = raw_df["id"].astype(str).map(lambda x: infer_design_stem(x, design_stems))
    dedup_stems = (
        filtered_df["id"].astype(str).map(lambda x: infer_design_stem(x, design_stems))
    )
    unmatched_count = int(raw_stems.isna().sum())
    if unmatched_count > 0:
        print(
            f"[Warning] Ignoring {unmatched_count} analyzed row(s) not matching "
            f"configured design specs {design_stems} during adaptive budget estimation."
        )

    per_target: dict[str, TargetBudgetEstimate] = {}
    for stem in design_stems:
        analyzed_count = int((raw_stems == stem).sum())
        if analyzed_count == 0:
            raise RuntimeError(
                f"No analyzed pilot designs found for target '{stem}' in "
                f"{omegaconf.OmegaConf.select(filter_cfg, 'design_dir')}. "
                "Cannot estimate adaptive sampling budget."
            )
        stem_mask = dedup_stems == stem
        unique_count = int(stem_mask.sum())
        passing_count = int((stem_mask & filtered_df["pass_filters"].astype(bool)).sum())
        per_target[stem] = estimate_target_budget(
            target=stem,
            pilot_backbones=pilot_actual_designs,
            analyzed_designs=analyzed_count,
            unique_designs=unique_count,
            passing_designs=passing_count,
            settings=settings,
            diffusion_batch_size=diffusion_batch_size,
            sequences_per_backbone=sequences_per_backbone,
        )

    governing_target = max(
        design_stems,
        key=lambda stem: (
            per_target[stem].selected_num_designs,
            -per_target[stem].lower_pass_rate,
        ),
    )
    governing = per_target[governing_target]
    selected_num_designs = governing.selected_num_designs
    target_batches = governing.target_batches
    effective_total_designs = governing.effective_total_designs

    raw_design_dir = Path(str(omegaconf.OmegaConf.select(design_cfg, "output")))
    completed_batches = _completed_sample_prefix(
        yaml_paths, raw_design_dir, target_batches, diffusion_batch_size
    )
    existing_batches = max(pilot_batches, completed_batches)
    already_satisfied = all(
        est.remaining_passing_needed == 0 and est.existing_backbones >= settings.min_designs
        for est in per_target.values()
    )
    needs_expansion = (not already_satisfied) and (target_batches > existing_batches)
    additional_batches = max(0, target_batches - existing_batches) if needs_expansion else 0
    additional_designs = additional_batches * diffusion_batch_size
    capped_at_max = any(est.capped_at_max for est in per_target.values())

    fingerprint = adaptive_config_fingerprint(
        settings,
        filter_cfg,
        design_stems=design_stems,
        diffusion_batch_size=diffusion_batch_size,
        sequences_per_backbone=sequences_per_backbone,
    )

    return AdaptiveBudgetPlan(
        config_fingerprint=fingerprint,
        settings=settings,
        pilot_actual_designs=pilot_actual_designs,
        pilot_batches=pilot_batches,
        existing_batches=existing_batches,
        diffusion_batch_size=diffusion_batch_size,
        sequences_per_backbone=sequences_per_backbone,
        selected_num_designs=selected_num_designs,
        target_batches=target_batches,
        effective_total_designs=effective_total_designs,
        additional_batches=additional_batches,
        additional_designs=additional_designs,
        needs_expansion=needs_expansion,
        capped_at_max=capped_at_max,
        governing_target=governing_target,
        per_target=per_target,
        filters=resolved_filters,
    )


def apply_stage2_adaptive_configs(
    *,
    output_dir: Path,
    steps_yaml_path: Path,
    steps_data: dict[str, Any],
    plan: AdaptiveBudgetPlan,
) -> Path:
    """Persist Stage-2 reuse configs, adaptive_budget.json, and resolved steps.yaml."""
    for step_info in steps_data["steps"]:
        step_name = step_info["name"]
        cfg_path = output_dir / step_info["config_file"]
        if step_name == "filtering":
            continue
        cfg = omegaconf.OmegaConf.load(cfg_path)
        if step_name == "design":
            cfg.data.cfg.multiplicity = plan.target_batches
            cfg.data.cfg.skip_existing = True
        elif step_name in {"inverse_folding", "folding", "design_folding", "affinity"}:
            cfg.data.skip_existing = True
        elif step_name == "esmfold2_scoring":
            cfg.reuse = True
        elif step_name == "analysis":
            if not bool(cfg.get("esmfold2_metrics", False)):
                cfg.data.skip_existing = True
        _atomic_save_omegaconf(cfg, cfg_path)

    receipt_path = output_dir / ADAPTIVE_BUDGET_FILENAME
    _atomic_write_text(
        receipt_path, json.dumps(plan.to_json_dict(), indent=2, sort_keys=False) + "\n"
    )

    updated_steps_data = dict(steps_data)
    updated_adaptive = dict(steps_data.get("adaptive_budget", {}))
    updated_adaptive.update(
        {
            "resolved": True,
            "selected_num_designs": plan.selected_num_designs,
            "target_batches": plan.target_batches,
            "effective_total_designs": plan.effective_total_designs,
            "additional_designs": plan.additional_designs,
            "governing_target": plan.governing_target,
            "config_fingerprint": plan.config_fingerprint,
            "receipt_file": ADAPTIVE_BUDGET_FILENAME,
        }
    )
    updated_steps_data["adaptive_budget"] = updated_adaptive
    _atomic_save_yaml(updated_steps_data, steps_yaml_path)
    return receipt_path


def format_adaptive_summary(plan: AdaptiveBudgetPlan, receipt_path: Path) -> str:
    """Format a concise human-readable summary of the adaptive budget decision."""
    lines = ["=== Adaptive sampling budget estimate ==="]
    conf_pct = plan.settings.confidence * 100.0
    bound_label = (
        "point estimate"
        if plan.settings.confidence == 0.5
        else f"{conf_pct:g}% Wilson lower bound"
    )
    for stem, est in plan.per_target.items():
        cap_note = " [capped at max_designs]" if est.capped_at_max else ""
        lines.append(
            f"  Target '{stem}': {est.passing_designs}/{est.denominator_designs} passing "
            f"(pass rate {est.raw_pass_rate * 100:.2f}%, {bound_label} "
            f"{est.lower_pass_rate * 100:.2f}%) -> {est.effective_total_designs:,} designs "
            f"({est.target_batches:,} batches){cap_note}"
        )
    if plan.needs_expansion:
        lines.append(
            f"Adaptive decision: expand to {plan.effective_total_designs:,} total designs "
            f"({plan.additional_designs:,} additional beyond {plan.existing_batches * plan.diffusion_batch_size:,} "
            f"existing; target passing={plan.settings.target_passing_designs:,}, "
            f"cap={plan.settings.max_designs:,})"
        )
    else:
        lines.append(
            f"Adaptive decision: pilot pool ({plan.existing_batches * plan.diffusion_batch_size:,} designs) "
            f"already meets target ({plan.effective_total_designs:,} designs; "
            f"target passing={plan.settings.target_passing_designs:,}); skipping Stage 2 generation"
        )
    lines.append(f"Saved adaptive budget summary to {receipt_path}")
    return "\n".join(lines)
