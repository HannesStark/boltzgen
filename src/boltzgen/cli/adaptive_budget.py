"""Two-stage pilot-and-expand adaptive sampling budget for BoltzGen."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import random
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import hydra
import numpy as np
import omegaconf
import yaml

from boltzgen.task.esmfold2.contract import REDESIGN_SCORE_KEY, SCORE_KEY

DEFAULT_NUM_DESIGNS = 10000
DEFAULT_PILOT_DESIGNS = 1000
DEFAULT_TARGET_PASSING_DESIGNS = 1000
DEFAULT_MAX_DESIGNS = 60000
DEFAULT_ADAPTIVE_CONFIDENCE = 0.95
ADAPTIVE_BUDGET_FILENAME = "adaptive_budget.json"
ADAPTIVE_FILTER_CONFIG_NAME = "adaptive_filter.yaml"
ADAPTIVE_STAGE2_SUBDIR = "stage2"

_MISSING = object()

_ADAPTIVE_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("pilot_designs", "--pilot_designs"),
    ("target_passing_designs", "--target_passing_designs"),
    ("min_designs", "--min_designs"),
    ("max_designs", "--max_designs"),
    ("adaptive_confidence", "--adaptive_confidence"),
)

_DISALLOWED_DESIGN_CONFIG_KEYS: tuple[str, ...] = (
    "data.cfg.multiplicity",
    "diffusion_samples",
    "data.cfg.diffusion_samples",
    "data.cfg.skip_existing",
    "data.cfg.skip_offset",
)

_DOWNSTREAM_SKIP_EXISTING_STEPS: frozenset[str] = frozenset(
    {"inverse_folding", "folding", "design_folding", "affinity"}
)

_FINGERPRINT_STEP_NAMES: tuple[str, ...] = (
    "design",
    "inverse_folding",
    "folding",
    "design_folding",
    "affinity",
    "esmfold2_scoring",
    "analysis",
)

_ARTIFACT_COMPAT_STEPS: tuple[str, ...] = (
    "inverse_folding",
    "folding",
    "design_folding",
    "affinity",
)

_TOP_LEVEL_EXCLUDED_FINGERPRINT_KEYS: frozenset[str] = frozenset(
    {
        "trainer",
        "devices",
        "slurm",
        "num_processes",
        "debug",
        "matmul_precision",
        "compile_pairformer",
        "compile_structure",
        "python",
        "reuse",
        "output",
        "design_dir",
        "outdir",
        "name",
    }
)

_DATA_EXCLUDED_FINGERPRINT_KEYS: frozenset[str] = frozenset(
    {
        "num_workers",
        "pin_memory",
        "design_dir",
        "output_dir",
        "skip_existing",
        "skip_existing_kind",
    }
)

_DATA_CFG_EXCLUDED_FINGERPRINT_KEYS: frozenset[str] = frozenset(
    {
        "num_workers",
        "pin_memory",
        "output_dir",
        "moldir",
        "skip_existing",
        "skip_offset",
    }
)

_WRITER_EXCLUDED_FINGERPRINT_KEYS: frozenset[str] = frozenset(
    {"output_dir", "design_dir"}
)

_EXPECTED_SKIP_EXISTING_KIND: dict[str, str] = {
    "inverse_folding": "inverse_fold",
    "folding": "folded",
    "design_folding": "design_folded",
    "affinity": "affinity",
    "analysis": "analyzed",
}

_ONE_TRAILING_INDEX_RE = re.compile(r"_\d+$")


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class AdaptiveBudgetSettings:
    """Validated user configuration for adaptive sampling budget selection."""

    pilot_designs: int = DEFAULT_PILOT_DESIGNS
    target_passing_designs: int = DEFAULT_TARGET_PASSING_DESIGNS
    min_designs: int = DEFAULT_PILOT_DESIGNS
    max_designs: int = DEFAULT_MAX_DESIGNS
    confidence: float = DEFAULT_ADAPTIVE_CONFIDENCE

    def __post_init__(self) -> None:
        _validate_positive_int(self.pilot_designs, "pilot_designs")
        _validate_positive_int(self.target_passing_designs, "target_passing_designs")
        _validate_positive_int(self.min_designs, "min_designs")
        _validate_positive_int(self.max_designs, "max_designs")
        if self.min_designs < self.pilot_designs:
            raise ValueError(
                f"min_designs ({self.min_designs}) must be >= "
                f"pilot_designs ({self.pilot_designs})"
            )
        if self.max_designs < self.min_designs:
            raise ValueError(
                f"max_designs ({self.max_designs}) must be >= "
                f"min_designs ({self.min_designs})"
            )
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not (0.5 <= float(self.confidence) < 1.0)
        ):
            raise ValueError(
                "confidence must be a finite number in [0.5, 1.0) "
                "(use 0.5 for the raw point estimate or 0.95 for a conservative "
                "95% lower bound)"
            )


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
    config_fingerprint_inputs: dict[str, Any]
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
            "schema_version": 2,
            "status": "resolved",
            "config_fingerprint": self.config_fingerprint,
            "config_fingerprint_inputs": self.config_fingerprint_inputs,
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


@dataclass(frozen=True)
class _Stage2HandoffMetadata:
    """Normalized decision metadata shared between Stage-2 handoff and crash recovery."""

    target_batches: int
    selected_num_designs: int
    effective_total_designs: int
    additional_designs: int
    governing_target: str
    config_fingerprint: str
    config_fingerprint_inputs: Mapping[str, Any] | None
    pilot_actual_designs: int
    diffusion_batch_size: int
    sequences_per_backbone: int


def resolve_adaptive_diffusion_batch_size(
    settings: AdaptiveBudgetSettings,
    requested_batch_size: int | None,
) -> int:
    """Choose and validate diffusion_batch_size so whole batches fit within max_designs."""
    if requested_batch_size is None:
        candidate = 1 if settings.pilot_designs < 100 else 10
        if candidate > 1 and (
            math.ceil(settings.pilot_designs / candidate) * candidate
            > settings.max_designs
            or math.ceil(settings.min_designs / candidate) * candidate
            > settings.max_designs
        ):
            candidate = 1
        batch_size = candidate
    else:
        batch_size = _validate_positive_int(
            requested_batch_size, "--diffusion_batch_size"
        )
    validate_batch_bounds(settings, batch_size)
    return batch_size


def validate_batch_bounds(
    settings: AdaptiveBudgetSettings, diffusion_batch_size: int
) -> tuple[int, int, int]:
    """Verify whole diffusion batches can satisfy pilot_designs, min_designs, and max_designs.

    Returns ``(pilot_batches, min_batches, max_batches)``.
    """
    _validate_positive_int(diffusion_batch_size, "diffusion_batch_size")
    pilot_batches = math.ceil(settings.pilot_designs / diffusion_batch_size)
    min_batches = math.ceil(settings.min_designs / diffusion_batch_size)
    max_batches = settings.max_designs // diffusion_batch_size
    pilot_actual = pilot_batches * diffusion_batch_size
    min_actual = min_batches * diffusion_batch_size
    if max_batches < 1 or pilot_batches > max_batches:
        raise ValueError(
            f"--max_designs ({settings.max_designs}) cannot fit the batch-rounded "
            f"pilot ({pilot_actual} designs = {pilot_batches} batch(es) x "
            f"diffusion_batch_size {diffusion_batch_size}); increase --max_designs "
            "or reduce --diffusion_batch_size"
        )
    if min_batches > max_batches:
        raise ValueError(
            f"--max_designs ({settings.max_designs}) cannot fit the batch-rounded "
            f"minimum ({min_actual} designs = {min_batches} batch(es) x "
            f"diffusion_batch_size {diffusion_batch_size}); increase --max_designs "
            "or adjust --min_designs/--diffusion_batch_size"
        )
    return pilot_batches, min_batches, max_batches


def _parse_dotlist_overrides(items: Sequence[str]) -> omegaconf.DictConfig:
    if not items:
        return omegaconf.OmegaConf.create({})
    parsed = omegaconf.OmegaConf.from_dotlist(list(items))
    if not isinstance(parsed, omegaconf.DictConfig):
        raise ValueError("Step --config overrides must resolve to a mapping")
    return parsed


def _dotlist_select(parsed: omegaconf.DictConfig, key: str) -> Any:
    try:
        return omegaconf.OmegaConf.select(parsed, key, default=_MISSING)
    except omegaconf.errors.ConfigAttributeError:
        return _MISSING


def resolve_adaptive_budget_settings(
    args: Any,
    user_design_config_args: Sequence[str] = (),
    *,
    user_config_args_by_step: Mapping[str, Sequence[str]] | None = None,
) -> AdaptiveBudgetSettings | None:
    """Validate CLI arguments and return adaptive settings, or None when disabled."""
    enabled = bool(getattr(args, "adaptive_budget", False))
    if not enabled:
        for attr, flag in _ADAPTIVE_ONLY_FLAGS:
            if getattr(args, attr, None) is not None:
                raise ValueError(f"{flag} requires --adaptive_budget")
        return None

    explicit_num_designs = bool(getattr(args, "_num_designs_explicit", False))
    raw_num_designs = getattr(args, "num_designs", None)
    if explicit_num_designs or (
        raw_num_designs is not None and raw_num_designs != DEFAULT_NUM_DESIGNS
    ):
        raise ValueError(
            "--adaptive_budget cannot be combined with --num_designs; "
            "use --pilot_designs, --min_designs, and --max_designs instead"
        )
    if getattr(args, "only_inverse_fold", False):
        raise ValueError("--adaptive_budget cannot be combined with --only_inverse_fold")

    design_overrides = _parse_dotlist_overrides(user_design_config_args)
    for key in _DISALLOWED_DESIGN_CONFIG_KEYS:
        if _dotlist_select(design_overrides, key) is not _MISSING:
            hint = (
                "use --reuse instead"
                if key in {"data.cfg.skip_existing", "data.cfg.skip_offset"}
                else "use --pilot_designs, --min_designs, --max_designs, "
                "and --diffusion_batch_size instead"
            )
            raise ValueError(
                f"--adaptive_budget cannot be combined with '--config design {key}=...'; "
                f"{hint}"
            )
    design_suffix = _dotlist_select(design_overrides, "writer.file_suffix")
    if design_suffix is not _MISSING and design_suffix not in (None, ""):
        raise ValueError(
            "--adaptive_budget does not support custom '--config design writer.file_suffix=...' "
            "because Stage-2 resume matches standard output filenames"
        )

    if user_config_args_by_step is not None:
        for step_name in sorted(_DOWNSTREAM_SKIP_EXISTING_STEPS):
            step_overrides = _parse_dotlist_overrides(
                user_config_args_by_step.get(step_name, ())
            )
            if _dotlist_select(step_overrides, "data.skip_existing") is False:
                raise ValueError(
                    f"--adaptive_budget cannot be combined with "
                    f"'--config {step_name} data.skip_existing=false'"
                )
            if _dotlist_select(step_overrides, "data.skip_existing_kind") is not _MISSING:
                raise ValueError(
                    f"--adaptive_budget cannot be combined with "
                    f"'--config {step_name} data.skip_existing_kind=...'"
                )
        analysis_overrides = _parse_dotlist_overrides(
            user_config_args_by_step.get("analysis", ())
        )
        if _dotlist_select(analysis_overrides, "data.skip_existing_kind") is not _MISSING:
            raise ValueError(
                "--adaptive_budget cannot be combined with "
                "'--config analysis data.skip_existing_kind=...'"
            )
        if_overrides = _parse_dotlist_overrides(
            user_config_args_by_step.get("inverse_folding", ())
        )
        if_suffix = _dotlist_select(if_overrides, "writer.file_suffix")
        if if_suffix is not _MISSING and if_suffix not in (None, ""):
            raise ValueError(
                "--adaptive_budget does not support custom "
                "'--config inverse_folding writer.file_suffix=...'"
            )
        esm_overrides = _parse_dotlist_overrides(
            user_config_args_by_step.get("esmfold2_scoring", ())
        )
        if _dotlist_select(esm_overrides, "reuse") is False:
            raise ValueError(
                "--adaptive_budget cannot be combined with "
                "'--config esmfold2_scoring reuse=false'"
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
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError(
            "--adaptive_confidence must be a finite number in [0.5, 1.0) "
            "(use 0.5 for the raw point estimate or 0.95 for a conservative 95% lower bound)"
        )
    try:
        settings = AdaptiveBudgetSettings(
            pilot_designs=pilot_designs,
            target_passing_designs=target_passing,
            min_designs=min_designs,
            max_designs=max_designs,
            confidence=float(confidence),
        )
    except ValueError as exc:
        msg = str(exc)
        for field_name, flag in (
            ("pilot_designs", "--pilot_designs"),
            ("target_passing_designs", "--target_passing_designs"),
            ("min_designs", "--min_designs"),
            ("max_designs", "--max_designs"),
            ("confidence", "--adaptive_confidence"),
        ):
            msg = msg.replace(field_name, flag)
        raise ValueError(msg) from exc

    diffusion_batch_size = getattr(args, "diffusion_batch_size", None)
    resolve_adaptive_diffusion_batch_size(settings, diffusion_batch_size)

    if not getattr(args, "skip_inverse_folding", False):
        if_num = getattr(args, "inverse_fold_num_sequences", 1)
        _validate_positive_int(if_num, "--inverse_fold_num_sequences")

    return settings


def adaptive_settings_from_meta(
    adaptive_meta: Mapping[str, Any],
) -> AdaptiveBudgetSettings:
    """Parse and validate AdaptiveBudgetSettings from steps.yaml metadata."""
    try:
        pilot_designs = adaptive_meta["pilot_designs"]
        target_passing = adaptive_meta["target_passing_designs"]
        min_designs = adaptive_meta["min_designs"]
        max_designs = adaptive_meta["max_designs"]
        confidence = adaptive_meta["confidence"]
    except KeyError as exc:
        raise ValueError(
            f"Missing required adaptive_budget field in steps.yaml: {exc}"
        ) from exc
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError(
            "adaptive_budget.confidence must be a finite number in [0.5, 1.0)"
        )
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
    _validate_positive_int(pilot_backbones, "pilot_backbones")
    _validate_positive_int(diffusion_batch_size, "diffusion_batch_size")
    _validate_positive_int(sequences_per_backbone, "sequences_per_backbone")
    _, min_batches, max_batches = validate_batch_bounds(settings, diffusion_batch_size)
    max_effective_designs = max_batches * diffusion_batch_size

    if analyzed_designs < 1:
        raise ValueError(f"Target '{target}' has no analyzed pilot designs")
    if unique_designs < 0 or unique_designs > analyzed_designs:
        raise ValueError(
            "unique_designs must satisfy 0 <= unique_designs <= analyzed_designs"
        )
    if passing_designs < 0 or passing_designs > unique_designs:
        raise ValueError(
            "passing_designs must satisfy 0 <= passing_designs <= unique_designs"
        )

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
        uncapped_num_designs = max_effective_designs
        capped_at_max = True
    else:
        if settings.confidence == 0.5:
            # Exact integer ceiling division avoids float rounding adding an extra batch.
            additional_slots = (
                remaining_passing_needed * denominator_designs + passing_designs - 1
            ) // passing_designs
        else:
            additional_slots = math.ceil(remaining_passing_needed / lower_pass_rate)
        additional_backbones = math.ceil(additional_slots / sequences_per_backbone)
        uncapped_num_designs = existing_backbones + additional_backbones
        capped_at_max = uncapped_num_designs > max_effective_designs

    selected_num_designs = min(
        max_effective_designs, max(settings.min_designs, uncapped_num_designs)
    )
    target_batches = min(
        max_batches,
        max(min_batches, math.ceil(selected_num_designs / diffusion_batch_size)),
    )
    effective_total_designs = target_batches * diffusion_batch_size
    if remaining_passing_needed > 0 and uncapped_num_designs > effective_total_designs:
        capped_at_max = True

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


def _strip_single_design_index(name: str, stem_set: set[str]) -> str | None:
    if name in stem_set:
        return name
    trimmed = _ONE_TRAILING_INDEX_RE.sub("", name)
    if trimmed != name and trimmed in stem_set:
        return trimmed
    return None


def infer_design_stem(
    design_id: str,
    design_stems: Sequence[str],
    *,
    design_file_suffix: str = "",
    inverse_fold_file_suffix: str = "",
) -> str | None:
    """Map a generated or inverse-folded design ID back to its input YAML stem."""
    stem_set = set(design_stems)
    if design_id in stem_set:
        return design_id

    if_base = design_id
    if inverse_fold_file_suffix and if_base.endswith(inverse_fold_file_suffix):
        if_base = if_base[: -len(inverse_fold_file_suffix)]

    # Try without stripping an inverse-fold sequence index first, then with one strip.
    layer_candidates = [if_base]
    without_if_idx = _ONE_TRAILING_INDEX_RE.sub("", if_base)
    if without_if_idx != if_base:
        layer_candidates.append(without_if_idx)

    for candidate in layer_candidates:
        raw_base = candidate
        if design_file_suffix:
            if raw_base.endswith(design_file_suffix):
                raw_base = raw_base[: -len(design_file_suffix)]
            else:
                continue
        matched = _strip_single_design_index(raw_base, stem_set)
        if matched is not None:
            return matched
        if raw_base.endswith("_gen"):
            legacy_match = _strip_single_design_index(raw_base[:-4], stem_set)
            if legacy_match is not None:
                return legacy_match
    return None


def _validate_unambiguous_stems(design_stems: Sequence[str]) -> None:
    stem_set = set(design_stems)
    if len(stem_set) != len(design_stems):
        raise ValueError("Design input filenames must have unique stems")
    for stem in design_stems:
        ancestor = stem
        for _ in range(2):
            next_ancestor = _ONE_TRAILING_INDEX_RE.sub("", ancestor)
            if next_ancestor == ancestor:
                break
            ancestor = next_ancestor
            if ancestor in stem_set:
                raise ValueError(
                    f"Ambiguous design specification stems '{ancestor}' and '{stem}' "
                    "under --adaptive_budget: numeric-suffixed stems can collide with "
                    "indexed outputs"
                )


def _file_sha256_or_none(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_yaml_paths(design_config: omegaconf.DictConfig) -> list[str]:
    raw_paths = omegaconf.OmegaConf.select(design_config, "data.cfg.yaml_path")
    if isinstance(raw_paths, (str, Path)):
        return [str(raw_paths)]
    if isinstance(raw_paths, (list, tuple, omegaconf.ListConfig)):
        return [str(p) for p in raw_paths]
    raise ValueError("Design config is missing data.cfg.yaml_path")


def normalize_yaml_inputs(yaml_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Return canonical path, stem, and content SHA-256 descriptors for design YAMLs."""
    return [
        {
            "path": str(Path(p).expanduser().resolve()),
            "stem": Path(p).stem,
            "sha256": _file_sha256_or_none(Path(p)),
        }
        for p in yaml_paths
    ]


def extract_sequences_per_backbone(
    inverse_folding_config: omegaconf.DictConfig | None,
) -> int:
    """Read and validate inverse_folding data.cfg.multiplicity (default 1 when omitted)."""
    if inverse_folding_config is None:
        return 1
    raw_mult = omegaconf.OmegaConf.select(
        inverse_folding_config, "data.cfg.multiplicity"
    )
    if raw_mult is None:
        return 1
    return _validate_positive_int(raw_mult, "inverse_folding data.cfg.multiplicity")


def _extract_writer_suffix(config: omegaconf.DictConfig | None) -> str:
    if config is None:
        return ""
    suffix = omegaconf.OmegaConf.select(config, "writer.file_suffix", default="")
    return "" if suffix is None else str(suffix)


def validate_adaptive_design_config(
    design_config: omegaconf.DictConfig,
    settings: AdaptiveBudgetSettings,
    *,
    is_resolved: bool = False,
    resolved_target_batches: int | None = None,
) -> tuple[list[str], int, int]:
    """Validate merged design config against adaptive settings.

    Returns ``(yaml_paths, diffusion_batch_size, multiplicity)``.
    """
    yaml_paths = _extract_yaml_paths(design_config)
    if not yaml_paths:
        raise ValueError("Design config contains no design_spec YAML paths")
    _validate_unambiguous_stems([Path(p).stem for p in yaml_paths])

    if _extract_writer_suffix(design_config):
        raise ValueError(
            "--adaptive_budget does not support custom design writer.file_suffix "
            "because Stage-2 resume matches standard output filenames"
        )

    raw_bs = omegaconf.OmegaConf.select(design_config, "diffusion_samples")
    diffusion_batch_size = _validate_positive_int(raw_bs, "design.diffusion_samples")
    resolved_cfg = omegaconf.OmegaConf.to_container(design_config, resolve=True)
    if isinstance(resolved_cfg, dict):
        data_cfg = (resolved_cfg.get("data") or {}).get("cfg") or {}
        data_bs = data_cfg.get("diffusion_samples")
        if data_bs is not None:
            data_bs_int = _validate_positive_int(
                data_bs, "design.data.cfg.diffusion_samples"
            )
            if data_bs_int != diffusion_batch_size:
                raise ValueError(
                    f"design.data.cfg.diffusion_samples ({data_bs_int}) must match "
                    f"design.diffusion_samples ({diffusion_batch_size})"
                )
        skip_offset = data_cfg.get("skip_offset")
        if skip_offset not in (None, 0):
            raise ValueError(
                f"design.data.cfg.skip_offset must be 0 or unset under --adaptive_budget "
                f"(got {skip_offset!r})"
            )

    raw_mult = omegaconf.OmegaConf.select(design_config, "data.cfg.multiplicity")
    multiplicity = _validate_positive_int(raw_mult, "design.data.cfg.multiplicity")
    _, _, max_batches = validate_batch_bounds(settings, diffusion_batch_size)
    if multiplicity > max_batches:
        raise ValueError(
            f"design.data.cfg.multiplicity ({multiplicity}) x diffusion_samples "
            f"({diffusion_batch_size}) = {multiplicity * diffusion_batch_size} exceeds "
            f"adaptive max_designs ({settings.max_designs})"
        )
    if (
        is_resolved
        and resolved_target_batches is not None
        and multiplicity != resolved_target_batches
    ):
        raise ValueError(
            f"Resolved design.data.cfg.multiplicity ({multiplicity}) does not match "
            f"adaptive_budget.target_batches ({resolved_target_batches}); "
            "re-run 'boltzgen configure ... --reuse' to update the budget"
        )
    return yaml_paths, diffusion_batch_size, multiplicity


def validate_adaptive_inverse_folding_config(
    inverse_folding_config: omegaconf.DictConfig | None,
) -> int:
    """Validate inverse_folding config for adaptive runs and return sequences_per_backbone."""
    if inverse_folding_config is None:
        return 1
    if _extract_writer_suffix(inverse_folding_config):
        raise ValueError(
            "--adaptive_budget does not support custom inverse_folding writer.file_suffix"
        )
    return extract_sequences_per_backbone(inverse_folding_config)


def validate_adaptive_analysis_config(
    analysis_config: omegaconf.DictConfig | None,
) -> None:
    """Reject polymer analysis configs that skip recomputation when ESMFold2 is active."""
    if analysis_config is None:
        return
    if bool(analysis_config.get("esmfold2_metrics", False)) and bool(
        omegaconf.OmegaConf.select(analysis_config, "data.skip_existing", default=False)
    ):
        raise ValueError(
            "--adaptive_budget cannot be combined with "
            "'--config analysis data.skip_existing=true' when ESMFold2 scoring is enabled"
        )


def validate_skip_existing_kind(step_name: str, cfg: omegaconf.DictConfig) -> None:
    """Verify a step config has not altered its expected skip_existing_kind."""
    expected_kind = _EXPECTED_SKIP_EXISTING_KIND.get(step_name)
    if expected_kind is not None:
        actual_kind = omegaconf.OmegaConf.select(
            cfg, "data.skip_existing_kind", default=None
        )
        if actual_kind is not None and str(actual_kind) != expected_kind:
            raise ValueError(
                f"Adaptive config for '{step_name}' must keep "
                f"data.skip_existing_kind='{expected_kind}' (got {actual_kind!r})"
            )


def validate_managed_stage2_reuse(
    step_name: str, cfg: omegaconf.DictConfig
) -> None:
    """Verify a resolved Stage-2 step config still enforces managed adaptive reuse."""
    if step_name == "design":
        if omegaconf.OmegaConf.select(cfg, "data.cfg.skip_existing") is not True:
            raise ValueError(
                "Resolved adaptive config for 'design' must keep data.cfg.skip_existing=true; "
                "re-run 'boltzgen configure ... --reuse' to rebuild configs"
            )
        skip_offset = omegaconf.OmegaConf.select(cfg, "data.cfg.skip_offset", default=0)
        if skip_offset not in (None, 0):
            raise ValueError(
                f"Resolved adaptive config for 'design' must keep data.cfg.skip_offset=0 "
                f"(got {skip_offset!r})"
            )
    elif step_name in _DOWNSTREAM_SKIP_EXISTING_STEPS:
        if omegaconf.OmegaConf.select(cfg, "data.skip_existing") is not True:
            raise ValueError(
                f"Resolved adaptive config for '{step_name}' must keep "
                "data.skip_existing=true; re-run 'boltzgen configure ... --reuse' "
                "to rebuild configs"
            )
    elif step_name == "esmfold2_scoring":
        if cfg.get("reuse") is not True:
            raise ValueError(
                "Resolved adaptive config for 'esmfold2_scoring' must keep reuse=true; "
                "re-run 'boltzgen configure ... --reuse' to rebuild configs"
            )
    elif step_name == "analysis":
        expected = not bool(cfg.get("esmfold2_metrics", False))
        actual = bool(omegaconf.OmegaConf.select(cfg, "data.skip_existing", default=False))
        if actual != expected:
            raise ValueError(
                f"Resolved adaptive config for 'analysis' must keep "
                f"data.skip_existing={str(expected).lower()}; re-run "
                "'boltzgen configure ... --reuse' to rebuild configs"
            )

    validate_skip_existing_kind(step_name, cfg)


def _normalized_filter_fingerprint_state(
    filter_config: omegaconf.DictConfig,
) -> dict[str, Any]:
    resolved = omegaconf.OmegaConf.to_container(filter_config, resolve=True)
    if not isinstance(resolved, dict):
        raise ValueError("Filtering config must resolve to a mapping")

    use_affinity = bool(resolved.get("use_affinity", False))
    esmfold2_redesign = bool(resolved.get("esmfold2_redesign", False))
    from_inverse_folded = bool(resolved.get("from_inverse_folded", True))
    filter_designfolding = bool(resolved.get("filter_designfolding", True))
    filter_bindingsite = bool(resolved.get("filter_bindingsite", False))
    filter_target_aligned = bool(resolved.get("filter_target_aligned", False))
    filter_cysteine = bool(resolved.get("filter_cysteine", True))
    filter_biased = bool(resolved.get("filter_biased", True))
    refolding_rmsd_threshold = float(resolved.get("refolding_rmsd_threshold", 2.5))

    raw_additional = resolved.get("additional_filters") or []
    additional_filters = [
        {
            "feature": str(rule["feature"]),
            "lower_is_better": bool(rule["lower_is_better"]),
            "threshold": (
                bool(rule["threshold"])
                if isinstance(rule["threshold"], bool)
                else float(rule["threshold"])
            ),
        }
        for rule in raw_additional
    ]

    # Mirror Filter.__init__ ranking metrics because Filter.load_dataframe uses them
    # to select which row survives duplicate-sequence deduplication before counting.
    if use_affinity:
        metrics: dict[str, float] = {
            "design_to_target_iptm": 1.1,
            "design_ptm": 1.1,
            "neg_min_design_to_target_pae": 1.1,
            "affinity_probability_binary1": 1.0,
            "plip_hbonds" + ("_refolded" if from_inverse_folded else ""): 2.0,
            "plip_saltbridge" + ("_refolded" if from_inverse_folded else ""): 2.0,
            "delta_sasa_refolded"
            if from_inverse_folded
            else "delta_sasa_original": 2.0,
        }
    else:
        esmfold2_key = REDESIGN_SCORE_KEY if esmfold2_redesign else SCORE_KEY
        metrics = {
            "design_ptm": 1.0,
            "plip_hbonds" + ("_refolded" if from_inverse_folded else ""): 2.0,
            "plip_saltbridge" + ("_refolded" if from_inverse_folded else ""): 2.0,
            "delta_sasa_refolded"
            if from_inverse_folded
            else "delta_sasa_original": 2.0,
            esmfold2_key: 1.0,
        }

    metrics_override = resolved.get("metrics_override")
    if isinstance(metrics_override, Mapping):
        for key, value in metrics_override.items():
            if value is None:
                metrics.pop(str(key), None)
            else:
                metrics[str(key)] = float(value)

    return {
        "use_affinity": use_affinity,
        "esmfold2_redesign": esmfold2_redesign,
        "from_inverse_folded": from_inverse_folded,
        "filter_designfolding": filter_designfolding,
        "filter_bindingsite": filter_bindingsite,
        "filter_target_aligned": filter_target_aligned,
        "filter_cysteine": filter_cysteine,
        "filter_biased": filter_biased,
        "refolding_rmsd_threshold": refolding_rmsd_threshold,
        "additional_filters": additional_filters,
        "metrics": metrics,
    }


def _canonicalize_step_config(
    step_name: str, cfg: omegaconf.DictConfig | None
) -> dict[str, Any] | None:
    """Canonicalize a resolved step config, excluding execution-only/managed fields."""
    if cfg is None:
        return None
    resolved = omegaconf.OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise ValueError(f"Step config '{step_name}' must resolve to a mapping")

    cleaned: dict[str, Any] = {
        str(k): v
        for k, v in resolved.items()
        if str(k) not in _TOP_LEVEL_EXCLUDED_FINGERPRINT_KEYS
    }
    if isinstance(cleaned.get("data"), dict):
        data_clean = {
            str(k): v
            for k, v in cleaned["data"].items()
            if str(k) not in _DATA_EXCLUDED_FINGERPRINT_KEYS
        }
        if isinstance(data_clean.get("cfg"), dict):
            cfg_clean = {
                str(k): v
                for k, v in data_clean["cfg"].items()
                if str(k) not in _DATA_CFG_EXCLUDED_FINGERPRINT_KEYS
            }
            if step_name == "design":
                cfg_clean.pop("multiplicity", None)
                raw_paths = cfg_clean.get("yaml_path")
                if isinstance(raw_paths, (str, Path)):
                    paths_list: list[str | Path] = [raw_paths]
                elif isinstance(raw_paths, list):
                    paths_list = raw_paths
                else:
                    raise ValueError("Design config is missing data.cfg.yaml_path")
                cfg_clean["yaml_path"] = normalize_yaml_inputs(paths_list)
            data_clean["cfg"] = cfg_clean
        cleaned["data"] = data_clean

    if isinstance(cleaned.get("writer"), dict):
        cleaned["writer"] = {
            str(k): v
            for k, v in cleaned["writer"].items()
            if str(k) not in _WRITER_EXCLUDED_FINGERPRINT_KEYS
        }

    if isinstance(cleaned.get("override"), dict):
        cleaned["override"] = {
            str(k): v
            for k, v in cleaned["override"].items()
            if str(k) != "use_kernels"
        }

    return cleaned


def build_adaptive_fingerprint_inputs(
    settings: AdaptiveBudgetSettings,
    filter_config: omegaconf.DictConfig,
    step_configs: Mapping[str, omegaconf.DictConfig | None],
) -> dict[str, Any]:
    """Build the canonical JSON-serializable fingerprint payload for an adaptive run."""
    payload: dict[str, Any] = {
        "schema_version": 3,
        "settings": asdict(settings),
        "filter": _normalized_filter_fingerprint_state(filter_config),
    }
    for step_name in _FINGERPRINT_STEP_NAMES:
        payload[step_name] = _canonicalize_step_config(
            step_name, step_configs.get(step_name)
        )
    return payload


def hash_fingerprint_inputs(payload: Mapping[str, Any]) -> str:
    """Compute the SHA-256 hex digest of a canonical adaptive fingerprint payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def adaptive_config_fingerprint(
    settings: AdaptiveBudgetSettings,
    filter_config: omegaconf.DictConfig,
    *,
    design_config: omegaconf.DictConfig,
    inverse_folding_config: omegaconf.DictConfig | None = None,
    folding_config: omegaconf.DictConfig | None = None,
    design_folding_config: omegaconf.DictConfig | None = None,
    affinity_config: omegaconf.DictConfig | None = None,
    esmfold2_scoring_config: omegaconf.DictConfig | None = None,
    analysis_config: omegaconf.DictConfig | None = None,
) -> str:
    """Hash all effective adaptive, generation, scoring, analysis, and filter settings."""
    payload = build_adaptive_fingerprint_inputs(
        settings,
        filter_config,
        {
            "design": design_config,
            "inverse_folding": inverse_folding_config,
            "folding": folding_config,
            "design_folding": design_folding_config,
            "affinity": affinity_config,
            "esmfold2_scoring": esmfold2_scoring_config,
            "analysis": analysis_config,
        },
    )
    return hash_fingerprint_inputs(payload)


def _validate_resolved_receipt(
    payload: Any, *, max_batches: int | None = None
) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or payload.get("status") != "resolved":
        return None
    decision = payload.get("decision")
    if not isinstance(decision, dict):
        return None
    selected = decision.get("selected_num_designs")
    target_batches = decision.get("target_batches")
    effective_total = decision.get("effective_total_designs")
    governing = decision.get("governing_target")
    needs_expansion = decision.get("needs_expansion")
    if (
        isinstance(selected, bool)
        or not isinstance(selected, int)
        or selected < 1
        or isinstance(target_batches, bool)
        or not isinstance(target_batches, int)
        or target_batches < 1
        or isinstance(effective_total, bool)
        or not isinstance(effective_total, int)
        or effective_total < 1
        or not isinstance(governing, str)
        or not governing
        or not isinstance(needs_expansion, bool)
    ):
        return None
    if max_batches is not None and target_batches > max_batches:
        return None
    return payload


def load_resolved_budget_receipt(
    output_dir: Path, *, max_batches: int | None = None
) -> dict[str, Any] | None:
    """Load and structurally validate adaptive_budget.json if present."""
    receipt_path = output_dir / ADAPTIVE_BUDGET_FILENAME
    if not receipt_path.is_file():
        return None
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return _validate_resolved_receipt(payload, max_batches=max_batches)


def load_matching_resolved_budget(
    output_dir: Path,
    expected_fingerprint: str,
    *,
    max_batches: int | None = None,
) -> dict[str, Any] | None:
    """Return a previously resolved adaptive budget receipt when its fingerprint matches."""
    payload = load_resolved_budget_receipt(output_dir, max_batches=max_batches)
    if payload is None:
        return None
    if payload.get("config_fingerprint") != expected_fingerprint:
        return None
    return payload


def match_partial_reuse_receipt(
    *,
    output_dir: Path,
    settings: AdaptiveBudgetSettings,
    design_specs: Sequence[str | Path],
    filter_config: omegaconf.DictConfig,
    enabled_step_configs: Mapping[str, omegaconf.DictConfig],
    requested_diffusion_batch_size: int | None = None,
) -> dict[str, Any] | None:
    """Match a non-design partial --steps reuse request against adaptive_budget.json."""
    receipt = load_resolved_budget_receipt(output_dir)
    if receipt is None:
        return None
    saved_inputs = receipt.get("config_fingerprint_inputs")
    if not isinstance(saved_inputs, dict):
        return None
    if saved_inputs.get("settings") != asdict(settings):
        return None
    if saved_inputs.get("filter") != _normalized_filter_fingerprint_state(filter_config):
        return None

    saved_design = saved_inputs.get("design")
    saved_yaml_inputs = (
        ((saved_design or {}).get("data") or {}).get("cfg") or {}
    ).get("yaml_path")
    if saved_yaml_inputs != normalize_yaml_inputs(design_specs):
        return None

    saved_bs = (
        saved_design.get("diffusion_samples")
        if isinstance(saved_design, dict)
        else None
    )
    if saved_bs is None:
        saved_bs = (receipt.get("parameters") or {}).get("diffusion_batch_size")
    if isinstance(saved_bs, bool) or not isinstance(saved_bs, int) or saved_bs < 1:
        return None
    if (
        requested_diffusion_batch_size is not None
        and requested_diffusion_batch_size != saved_bs
    ):
        return None
    if receipt["decision"]["target_batches"] > settings.max_designs // saved_bs:
        return None

    for step_name, cfg in enabled_step_configs.items():
        if step_name == "filtering":
            continue
        if _canonicalize_step_config(step_name, cfg) != saved_inputs.get(step_name):
            return None
    return receipt


def _has_existing_design_outputs(output_dir: Path) -> str | None:
    """Return the first subdirectory containing existing design/analysis outputs, or None."""
    for subdir_name in ("intermediate_designs", "intermediate_designs_inverse_folded"):
        subdir = output_dir / subdir_name
        if not subdir.is_dir():
            continue
        for entry in subdir.iterdir():
            if not entry.is_file():
                continue
            if (
                entry.suffix.lower() in {".cif", ".pdb"}
                and not entry.stem.endswith("_native")
            ) or (
                entry.name.startswith("aggregate_metrics_")
                and entry.suffix.lower() == ".csv"
            ):
                return subdir_name
        metrics_dir = subdir / "metrics"
        if metrics_dir.is_dir() and any(metrics_dir.glob("metrics_*.npz")):
            return f"{subdir_name}/metrics"
    return None


def ensure_clean_adaptive_output_dir(output_dir: Path) -> None:
    """Reject fresh (non---reuse) adaptive runs in directories with existing outputs."""
    dirty_subdir = _has_existing_design_outputs(output_dir)
    if dirty_subdir is not None:
        raise ValueError(
            f"Output directory '{output_dir}' already contains existing design or "
            f"analysis outputs under '{dirty_subdir}/'; pass --reuse to reuse "
            "existing outputs or choose a fresh --output directory with "
            "--adaptive_budget"
        )


def _load_previous_fingerprint_inputs(output_dir: Path) -> dict[str, Any] | None:
    receipt = load_resolved_budget_receipt(output_dir)
    if receipt is not None and isinstance(
        receipt.get("config_fingerprint_inputs"), dict
    ):
        return receipt["config_fingerprint_inputs"]
    steps_yaml_path = output_dir / "steps.yaml"
    if not steps_yaml_path.is_file():
        return None
    try:
        steps_data = yaml.safe_load(steps_yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(steps_data, dict):
        return None
    adaptive_meta = steps_data.get("adaptive_budget")
    if isinstance(adaptive_meta, dict) and isinstance(
        adaptive_meta.get("config_fingerprint_inputs"), dict
    ):
        return adaptive_meta["config_fingerprint_inputs"]
    return None


def validate_reuse_artifact_compatibility(
    output_dir: Path,
    new_fp_inputs: Mapping[str, Any],
    *,
    analysis_skips_existing: bool,
    previous_fp_inputs: Mapping[str, Any] | None = None,
) -> None:
    """Reject --reuse when filename-matched generation inputs changed against existing artifacts."""
    if _has_existing_design_outputs(output_dir) is None:
        return
    prev_inputs = (
        dict(previous_fp_inputs)
        if previous_fp_inputs is not None
        else _load_previous_fingerprint_inputs(output_dir)
    )
    if prev_inputs is None:
        return

    changed: list[str] = []

    prev_design = prev_inputs.get("design")
    new_design = new_fp_inputs.get("design")
    if isinstance(prev_design, dict) and isinstance(new_design, dict):
        prev_design_copy = json.loads(json.dumps(prev_design))
        new_design_copy = json.loads(json.dumps(new_design))
        prev_yamls = (
            (prev_design_copy.get("data") or {}).get("cfg") or {}
        ).pop("yaml_path", None)
        new_yamls = (
            (new_design_copy.get("data") or {}).get("cfg") or {}
        ).pop("yaml_path", None)
        if prev_design_copy != new_design_copy:
            changed.append("design")
        elif isinstance(prev_yamls, list) and isinstance(new_yamls, list):
            # Allow adding a new target YAML to a multi-target reuse directory,
            # but reject changing any already-present stem or dropping a stem whose
            # raw outputs still remain on disk.
            prev_by_stem = {item["stem"]: item for item in prev_yamls}
            new_by_stem = {item["stem"]: item for item in new_yamls}
            for item in new_yamls:
                prior = prev_by_stem.get(item["stem"])
                if prior is not None and prior != item:
                    changed.append(f"design_spec '{item['stem']}'")
                    break
            dropped_stems = [
                stem for stem in prev_by_stem if stem not in new_by_stem
            ]
            if dropped_stems:
                # Check saved stems directly (never resolved symlink target basenames)
                # across both raw and inverse-folded artifact directories.
                dropped_placeholder_paths = [f"{s}.yaml" for s in dropped_stems]
                raw_dir = output_dir / "intermediate_designs"
                dropped_raw_inv, _ = _inventory_raw_backbones(
                    dropped_placeholder_paths, raw_dir
                )
                if_dir = output_dir / "intermediate_designs_inverse_folded"
                if_ids = _inventory_design_dir_ids(if_dir)
                still_on_disk = [
                    s
                    for s in dropped_stems
                    if dropped_raw_inv.get(s)
                    or any(
                        infer_design_stem(did, dropped_stems) == s for did in if_ids
                    )
                ]
                if still_on_disk:
                    changed.append(
                        f"dropped design_spec(s) still on disk: {', '.join(still_on_disk)}"
                    )
    elif prev_design != new_design:
        changed.append("design")

    for step_name in _ARTIFACT_COMPAT_STEPS:
        if prev_inputs.get(step_name) != new_fp_inputs.get(step_name):
            changed.append(step_name)

    if analysis_skips_existing and prev_inputs.get("analysis") != new_fp_inputs.get(
        "analysis"
    ):
        changed.append("analysis")

    if changed:
        raise ValueError(
            f"Cannot --reuse existing adaptive outputs in '{output_dir}' after changing "
            f"artifact-generation settings ({', '.join(changed)}); BoltzGen matches "
            "reused outputs by filename and would certify or mix stale artifacts with "
            "the new configuration. Use a fresh --output directory."
        )


def validate_step_matches_resolved_inputs(
    step_name: str,
    cfg: omegaconf.DictConfig,
    saved_fp_inputs: Mapping[str, Any] | None,
) -> None:
    """Verify an executed non-filtering step still matches its resolved canonical config."""
    if saved_fp_inputs is None or step_name not in _FINGERPRINT_STEP_NAMES:
        return
    if _canonicalize_step_config(step_name, cfg) != saved_fp_inputs.get(step_name):
        raise ValueError(
            f"Saved configuration for '{step_name}' no longer matches the resolved "
            "adaptive_budget fingerprint in steps.yaml; re-run "
            "'boltzgen configure ... --reuse' to update configs."
        )


def _union_count(sorted_indices: Sequence[int], num_prefix: int) -> int:
    """Return |sorted_indices U {0, ..., num_prefix - 1}| in O(log N) time."""
    above = len(sorted_indices) - bisect.bisect_left(sorted_indices, num_prefix)
    return num_prefix + above


def _largest_feasible_batches(
    sorted_inventory: Mapping[str, Sequence[int]],
    design_stems: Sequence[str],
    *,
    upper_batches: int,
    diffusion_batch_size: int,
    max_designs: int,
) -> int:
    """Return the largest k in [0, upper_batches] where no target crosses max_designs."""

    def _feasible(k: int) -> bool:
        prefix = k * diffusion_batch_size
        return all(
            _union_count(sorted_inventory[s], prefix)
            <= max(max_designs, len(sorted_inventory[s]))
            for s in design_stems
        )

    if _feasible(upper_batches):
        return upper_batches
    lo, hi = 0, upper_batches
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _feasible(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def validate_design_sparse_cap(
    design_config: omegaconf.DictConfig,
    settings: AdaptiveBudgetSettings,
    *,
    target_batches: int | None = None,
) -> None:
    """Reject design dispatch when existing sparse outputs + scheduled batches exceed max_designs."""
    yaml_paths = _extract_yaml_paths(design_config)
    design_stems = [Path(p).stem for p in yaml_paths]
    diffusion_batch_size = int(
        omegaconf.OmegaConf.select(design_config, "diffusion_samples")
    )
    batches = (
        int(target_batches)
        if target_batches is not None
        else int(omegaconf.OmegaConf.select(design_config, "data.cfg.multiplicity"))
    )
    raw_design_dir = Path(str(omegaconf.OmegaConf.select(design_config, "output")))
    raw_inventory, _ = _inventory_raw_backbones(yaml_paths, raw_design_dir)
    prefix = batches * diffusion_batch_size
    for stem in design_stems:
        sorted_idxs = sorted(raw_inventory[stem])
        if not sorted_idxs:
            continue
        final_count = _union_count(sorted_idxs, prefix)
        if final_count > max(settings.max_designs, len(sorted_idxs)):
            raise ValueError(
                f"Existing sparse outputs for '{stem}' ({len(sorted_idxs)} designs on disk) "
                f"plus scheduled slots ({prefix}) would produce {final_count} total designs, "
                f"exceeding --max_designs ({settings.max_designs}); clean incomplete "
                "outputs or use a fresh --output directory"
            )


validate_pilot_sparse_cap = validate_design_sparse_cap


def _inventory_raw_backbones(
    yaml_paths: Sequence[str],
    raw_design_dir: Path,
    *,
    design_file_suffix: str = "",
) -> tuple[dict[str, set[int]], set[str]]:
    """Return completed per-stem backbone index sets and completed raw stems on disk."""
    stems = [Path(p).stem for p in yaml_paths]
    stem_set = set(stems)
    indices: dict[str, set[int]] = {stem: set() for stem in stems}
    raw_file_stems: set[str] = set()
    if not raw_design_dir.is_dir():
        return indices, raw_file_stems

    for path in raw_design_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".cif":
            continue
        output_stem = path.stem
        if output_stem.endswith("_native"):
            continue
        if not path.with_suffix(".npz").is_file():
            continue
        base = output_stem
        if design_file_suffix:
            if not base.endswith(design_file_suffix):
                continue
            base = base[: -len(design_file_suffix)]
        if base in stem_set:
            indices[base].add(0)
            raw_file_stems.add(output_stem)
            continue
        source_stem, sep, sample = base.rpartition("_")
        if sep and source_stem in stem_set and sample.isdigit():
            indices[source_stem].add(int(sample))
            raw_file_stems.add(output_stem)
    return indices, raw_file_stems


def _completed_prefix_from_inventory(
    design_stems: Sequence[str],
    raw_inventory: Mapping[str, set[int]],
    max_batches_to_scan: int,
    diffusion_batch_size: int,
) -> int:
    """Count contiguous completed batches shared by every input stem."""
    completed = 0
    for batch_idx in range(max_batches_to_scan):
        for stem in design_stems:
            stem_indices = raw_inventory[stem]
            for n in range(diffusion_batch_size):
                if (batch_idx * diffusion_batch_size + n) not in stem_indices:
                    return completed
        completed += 1
    return completed


def _inventory_design_dir_ids(design_dir: Path) -> set[str]:
    if not design_dir.is_dir():
        return set()
    return {
        path.stem
        for path in design_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".cif", ".pdb"}
        and not path.stem.endswith("_native")
    }


def validate_existing_inverse_fold_layout(
    *,
    raw_design_dir: Path,
    if_design_dir: Path,
    yaml_paths: Sequence[str],
    sequences_per_backbone: int,
    design_file_suffix: str = "",
    inverse_fold_file_suffix: str = "",
) -> None:
    """Verify every configured-target inverse-fold file maps to a valid raw parent and seq index."""
    if not if_design_dir.is_dir() or if_design_dir.resolve() == raw_design_dir.resolve():
        return
    design_stems = [Path(p).stem for p in yaml_paths]
    _, raw_file_stems = _inventory_raw_backbones(
        yaml_paths, raw_design_dir, design_file_suffix=design_file_suffix
    )
    if_ids = _inventory_design_dir_ids(if_design_dir)
    if not if_ids:
        return

    if sequences_per_backbone == 1:
        expected_if_ids = {
            f"{raw_stem}{inverse_fold_file_suffix}" for raw_stem in raw_file_stems
        }
    else:
        num_digits = len(str(sequences_per_backbone - 1))
        expected_if_ids = {
            f"{raw_stem}_{seq_idx:0{num_digits}d}{inverse_fold_file_suffix}"
            for raw_stem in raw_file_stems
            for seq_idx in range(sequences_per_backbone)
        }

    unexpected = [
        design_id
        for design_id in sorted(if_ids)
        if infer_design_stem(
            design_id,
            design_stems,
            design_file_suffix=design_file_suffix,
            inverse_fold_file_suffix=inverse_fold_file_suffix,
        )
        is not None
        and design_id not in expected_if_ids
    ]

    if unexpected:
        preview = ", ".join(unexpected[:5])
        raise ValueError(
            f"Incompatible or orphan inverse-folded outputs in '{if_design_dir}' for "
            f"sequences_per_backbone={sequences_per_backbone} "
            f"(e.g. {preview}); ensure every inverse-folded file matches a completed "
            "raw backbone or use a fresh --output directory"
        )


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


def apply_managed_stage2_reuse(
    step_name: str, cfg: omegaconf.DictConfig, *, target_batches: int
) -> omegaconf.DictConfig:
    """Apply and verify managed Stage-2/resolved reuse settings on one step config."""
    if step_name == "design":
        cfg.data.cfg.multiplicity = int(target_batches)
        cfg.data.cfg.skip_existing = True
    elif step_name in _DOWNSTREAM_SKIP_EXISTING_STEPS:
        cfg.data.skip_existing = True
    elif step_name == "esmfold2_scoring":
        cfg.reuse = True
    elif step_name == "analysis":
        cfg.data.skip_existing = not bool(cfg.get("esmfold2_metrics", False))
    validate_managed_stage2_reuse(step_name, cfg)
    return cfg


def evaluate_pilot_and_plan_budget(
    *,
    output_dir: Path,
    adaptive_meta: Mapping[str, Any],
    design_config_path: Path,
    filter_config_path: Path,
    inverse_folding_config_path: Path | None = None,
    step_config_paths: Mapping[str, Path] | None = None,
) -> AdaptiveBudgetPlan:
    """Evaluate pilot outputs using the exact configured Filter rules and select total budget."""
    design_cfg = omegaconf.OmegaConf.load(design_config_path)
    filter_cfg = omegaconf.OmegaConf.load(filter_config_path)
    settings = adaptive_settings_from_meta(adaptive_meta)

    yaml_paths, diffusion_batch_size, pilot_batches = validate_adaptive_design_config(
        design_cfg, settings
    )
    _, min_batches, max_batches = validate_batch_bounds(settings, diffusion_batch_size)
    design_stems = [Path(p).stem for p in yaml_paths]
    pilot_actual_designs = pilot_batches * diffusion_batch_size

    step_paths = dict(step_config_paths or {})
    if inverse_folding_config_path is None and "inverse_folding" in step_paths:
        inverse_folding_config_path = step_paths["inverse_folding"]

    if_cfg: omegaconf.DictConfig | None = None
    if inverse_folding_config_path is not None and inverse_folding_config_path.is_file():
        if_cfg = omegaconf.OmegaConf.load(inverse_folding_config_path)
        sequences_per_backbone = validate_adaptive_inverse_folding_config(if_cfg)
    else:
        sequences_per_backbone = _validate_positive_int(
            adaptive_meta.get("sequences_per_backbone", 1), "sequences_per_backbone"
        )

    def _load_optional(name: str) -> omegaconf.DictConfig | None:
        path = step_paths.get(name)
        return (
            omegaconf.OmegaConf.load(path)
            if path is not None and path.is_file()
            else None
        )

    step_configs: dict[str, omegaconf.DictConfig | None] = {
        "design": design_cfg,
        "inverse_folding": if_cfg,
        "folding": _load_optional("folding"),
        "design_folding": _load_optional("design_folding"),
        "affinity": _load_optional("affinity"),
        "esmfold2_scoring": _load_optional("esmfold2_scoring"),
        "analysis": _load_optional("analysis"),
    }
    validate_adaptive_analysis_config(step_configs["analysis"])

    raw_design_dir = Path(str(omegaconf.OmegaConf.select(design_cfg, "output")))

    # Resolve all interpolations (e.g. ${outdir}) BEFORE redirecting outdir to tmp_dir.
    resolved_filter_cfg = omegaconf.OmegaConf.create(
        omegaconf.OmegaConf.to_container(filter_cfg, resolve=True)
    )
    design_dir = Path(str(omegaconf.OmegaConf.select(resolved_filter_cfg, "design_dir")))
    if if_cfg is not None:
        validate_existing_inverse_fold_layout(
            raw_design_dir=raw_design_dir,
            if_design_dir=design_dir,
            yaml_paths=yaml_paths,
            sequences_per_backbone=sequences_per_backbone,
        )

    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    try:
        with tempfile.TemporaryDirectory(prefix="boltzgen-adaptive-filter-") as tmp_dir:
            filter_task = hydra.utils.instantiate(resolved_filter_cfg, outdir=tmp_dir)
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

    raw_ids = raw_df["id"].astype(str)
    raw_stems = raw_ids.map(lambda x: infer_design_stem(x, design_stems))
    dedup_stems = filtered_df["id"].astype(str).map(
        lambda x: infer_design_stem(x, design_stems)
    )

    unmatched_count = int(raw_stems.isna().sum())
    if unmatched_count > 0:
        print(
            f"[Warning] Ignoring {unmatched_count} analyzed row(s) not matching "
            f"configured design specs {design_stems} during adaptive budget estimation."
        )

    for stem in design_stems:
        if int((raw_stems == stem).sum()) == 0:
            raise RuntimeError(
                f"No analyzed pilot designs found for target '{stem}' in "
                f"{design_dir}. Cannot estimate adaptive sampling budget."
            )

    present_design_ids = _inventory_design_dir_ids(design_dir)
    orphan_ids = [
        row_id for row_id in raw_ids.tolist() if row_id not in present_design_ids
    ]
    if orphan_ids:
        preview = ", ".join(orphan_ids[:5])
        raise RuntimeError(
            f"Analyzed metrics in '{design_dir}' contain {len(orphan_ids)} row(s) "
            f"whose structure files are missing on disk (e.g. {preview}); remove "
            "stale metrics_*.npz files or run in a clean --output directory"
        )

    raw_inventory, _ = _inventory_raw_backbones(yaml_paths, raw_design_dir)

    per_target: dict[str, TargetBudgetEstimate] = {}
    for stem in design_stems:
        analyzed_count = int((raw_stems == stem).sum())
        stem_mask = dedup_stems == stem
        unique_count = int(stem_mask.sum())
        passing_count = int((stem_mask & filtered_df["pass_filters"].astype(bool)).sum())
        on_disk_backbones = len(raw_inventory[stem])
        attempted_backbones = max(pilot_actual_designs, on_disk_backbones)
        per_target[stem] = estimate_target_budget(
            target=stem,
            pilot_backbones=attempted_backbones,
            analyzed_designs=analyzed_count,
            unique_designs=unique_count,
            passing_designs=passing_count,
            settings=settings,
            diffusion_batch_size=diffusion_batch_size,
            sequences_per_backbone=sequences_per_backbone,
        )

    unsatisfied_stems = [
        stem
        for stem in design_stems
        if per_target[stem].remaining_passing_needed > 0
        or per_target[stem].existing_backbones < settings.min_designs
    ]
    already_satisfied = len(unsatisfied_stems) == 0

    candidate_stems = unsatisfied_stems if unsatisfied_stems else design_stems
    governing_target = max(
        candidate_stems,
        key=lambda stem: (
            per_target[stem].selected_num_designs,
            -per_target[stem].lower_pass_rate,
        ),
    )
    governing = per_target[governing_target]

    max_on_disk_idx = max(
        (max(idxs) for idxs in raw_inventory.values() if idxs), default=-1
    )
    scan_upper_batches = max(
        governing.target_batches,
        pilot_batches,
        (max_on_disk_idx // diffusion_batch_size) + 1 if max_on_disk_idx >= 0 else 0,
    )
    existing_batches = _completed_prefix_from_inventory(
        design_stems, raw_inventory, scan_upper_batches, diffusion_batch_size
    )

    sorted_inventory = {stem: sorted(raw_inventory[stem]) for stem in design_stems}
    capped_at_max = any(est.capped_at_max for est in per_target.values())
    if already_satisfied:
        # Honor min_designs while ensuring replay never fills sparse holes past max_designs.
        desired_batches = min(max_batches, max(min_batches, existing_batches))
        target_batches = _largest_feasible_batches(
            sorted_inventory,
            design_stems,
            upper_batches=desired_batches,
            diffusion_batch_size=diffusion_batch_size,
            max_designs=settings.max_designs,
        )
        if target_batches < 1 or any(
            _union_count(sorted_inventory[s], target_batches * diffusion_batch_size)
            < settings.min_designs
            for s in design_stems
        ):
            raise ValueError(
                "Cannot schedule a shared adaptive batch count for existing sparse "
                "outputs without exceeding --max_designs or falling below --min_designs; "
                "clean incomplete outputs or run targets in separate --output directories"
            )
        min_total = min(
            _union_count(sorted_inventory[s], target_batches * diffusion_batch_size)
            for s in design_stems
        )
        effective_total_designs = max(target_batches * diffusion_batch_size, min_total)
        selected_num_designs = min(settings.max_designs, effective_total_designs)
        needs_expansion = False
    else:
        target_batches = _largest_feasible_batches(
            sorted_inventory,
            design_stems,
            upper_batches=governing.target_batches,
            diffusion_batch_size=diffusion_batch_size,
            max_designs=settings.max_designs,
        )
        if target_batches < 1 or any(
            _union_count(sorted_inventory[s], target_batches * diffusion_batch_size)
            < settings.min_designs
            for s in design_stems
        ):
            raise ValueError(
                "Cannot schedule a shared adaptive batch count for existing sparse "
                "outputs without exceeding --max_designs or falling below --min_designs; "
                "clean incomplete outputs or run targets in separate --output directories"
            )
        if target_batches < governing.target_batches:
            capped_at_max = True

        # Do not schedule extra Stage-2 batches beyond pilot_batches when already capped.
        needs_expansion = target_batches > max(pilot_batches, existing_batches)
        gov_total = _union_count(
            sorted_inventory[governing_target],
            target_batches * diffusion_batch_size,
        )
        effective_total_designs = max(
            target_batches * diffusion_batch_size, gov_total
        )
        selected_num_designs = min(
            governing.selected_num_designs, effective_total_designs
        )

    additional_batches = (
        max(0, target_batches - existing_batches) if needs_expansion else 0
    )
    additional_designs = additional_batches * diffusion_batch_size

    fp_inputs = build_adaptive_fingerprint_inputs(settings, filter_cfg, step_configs)
    fingerprint = hash_fingerprint_inputs(fp_inputs)

    return AdaptiveBudgetPlan(
        config_fingerprint=fingerprint,
        config_fingerprint_inputs=fp_inputs,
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


def _stage_stage2_configs_and_swap_manifest(
    *,
    output_dir: Path,
    steps_yaml_path: Path,
    steps_data: Mapping[str, Any],
    meta: _Stage2HandoffMetadata,
    receipt_payload: Mapping[str, Any] | None,
) -> tuple[Path, list[tuple[str, Path]]]:
    """Write Stage-2 configs under config/stage2/, save receipt, and atomically swap steps.yaml."""
    stage2_dir = output_dir / "config" / ADAPTIVE_STAGE2_SUBDIR
    stage2_dir.mkdir(parents=True, exist_ok=True)

    updated_step_entries: list[dict[str, str]] = []
    stage2_resolved_steps: list[tuple[str, Path]] = []
    for step_info in steps_data["steps"]:
        step_name = str(step_info["name"])
        src_path = output_dir / str(step_info["config_file"])
        if step_name == "filtering":
            updated_step_entries.append(
                {"name": step_name, "config_file": str(step_info["config_file"])}
            )
            stage2_resolved_steps.append((step_name, src_path))
            continue

        cfg = omegaconf.OmegaConf.load(src_path)
        apply_managed_stage2_reuse(step_name, cfg, target_batches=meta.target_batches)
        dst_path = stage2_dir / f"{step_name}.yaml"
        _atomic_save_omegaconf(cfg, dst_path)
        rel_path = str(dst_path.relative_to(output_dir))
        updated_step_entries.append({"name": step_name, "config_file": rel_path})
        stage2_resolved_steps.append((step_name, dst_path))

    receipt_path = output_dir / ADAPTIVE_BUDGET_FILENAME
    if receipt_payload is not None:
        _atomic_write_text(
            receipt_path, json.dumps(receipt_payload, indent=2, sort_keys=False) + "\n"
        )

    updated_steps_data = dict(steps_data)
    updated_steps_data["steps"] = updated_step_entries
    updated_adaptive = dict(steps_data.get("adaptive_budget", {}))
    updated_adaptive.update(
        {
            "resolved": True,
            "pilot_actual_designs": int(meta.pilot_actual_designs),
            "diffusion_batch_size": int(meta.diffusion_batch_size),
            "sequences_per_backbone": int(meta.sequences_per_backbone),
            "selected_num_designs": int(meta.selected_num_designs),
            "target_batches": int(meta.target_batches),
            "effective_total_designs": int(meta.effective_total_designs),
            "additional_designs": int(meta.additional_designs),
            "governing_target": str(meta.governing_target),
            "config_fingerprint": str(meta.config_fingerprint),
            "receipt_file": ADAPTIVE_BUDGET_FILENAME,
        }
    )
    if meta.config_fingerprint_inputs is not None:
        updated_adaptive["config_fingerprint_inputs"] = dict(
            meta.config_fingerprint_inputs
        )
    updated_steps_data["adaptive_budget"] = updated_adaptive
    _atomic_save_yaml(updated_steps_data, steps_yaml_path)
    return receipt_path, stage2_resolved_steps


def apply_stage2_adaptive_configs(
    *,
    output_dir: Path,
    steps_yaml_path: Path,
    steps_data: dict[str, Any],
    plan: AdaptiveBudgetPlan,
) -> tuple[Path, list[tuple[str, Path]]]:
    """Persist Stage-2 configs under config/stage2/, adaptive_budget.json, and steps.yaml."""
    return _stage_stage2_configs_and_swap_manifest(
        output_dir=output_dir,
        steps_yaml_path=steps_yaml_path,
        steps_data=steps_data,
        meta=_Stage2HandoffMetadata(
            target_batches=plan.target_batches,
            selected_num_designs=plan.selected_num_designs,
            effective_total_designs=plan.effective_total_designs,
            additional_designs=plan.additional_designs,
            governing_target=plan.governing_target,
            config_fingerprint=plan.config_fingerprint,
            config_fingerprint_inputs=plan.config_fingerprint_inputs,
            pilot_actual_designs=plan.pilot_actual_designs,
            diffusion_batch_size=plan.diffusion_batch_size,
            sequences_per_backbone=plan.sequences_per_backbone,
        ),
        receipt_payload=plan.to_json_dict(),
    )


def recover_interrupted_stage2_handoff(
    *,
    output_dir: Path,
    steps_yaml_path: Path,
    steps_data: dict[str, Any],
    receipt: Mapping[str, Any],
) -> tuple[Path, list[tuple[str, Path]], bool]:
    """Finish an interrupted Stage-2 handoff idempotently from an existing receipt."""
    decision = receipt["decision"]
    params = receipt.get("parameters", {})
    prior_meta = steps_data.get("adaptive_budget", {})
    fp_inputs = receipt.get("config_fingerprint_inputs")
    receipt_path, stage2_steps = _stage_stage2_configs_and_swap_manifest(
        output_dir=output_dir,
        steps_yaml_path=steps_yaml_path,
        steps_data=steps_data,
        meta=_Stage2HandoffMetadata(
            target_batches=int(decision["target_batches"]),
            selected_num_designs=int(decision["selected_num_designs"]),
            effective_total_designs=int(decision["effective_total_designs"]),
            additional_designs=int(decision.get("additional_designs", 0)),
            governing_target=str(decision["governing_target"]),
            config_fingerprint=str(receipt["config_fingerprint"]),
            config_fingerprint_inputs=fp_inputs if isinstance(fp_inputs, dict) else None,
            pilot_actual_designs=int(
                params.get(
                    "pilot_actual_designs",
                    prior_meta.get("pilot_actual_designs", 1),
                )
            ),
            diffusion_batch_size=int(
                params.get(
                    "diffusion_batch_size",
                    prior_meta.get("diffusion_batch_size", 1),
                )
            ),
            sequences_per_backbone=int(
                params.get(
                    "sequences_per_backbone",
                    prior_meta.get("sequences_per_backbone", 1),
                )
            ),
        ),
        receipt_payload=None,
    )
    needs_expansion = bool(decision.get("needs_expansion", False))
    return receipt_path, stage2_steps, needs_expansion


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
    existing_designs = plan.existing_batches * plan.diffusion_batch_size
    if plan.needs_expansion:
        lines.append(
            f"Adaptive decision: expand to {plan.effective_total_designs:,} total designs "
            f"({plan.additional_designs:,} additional beyond {existing_designs:,} "
            f"existing; target passing={plan.settings.target_passing_designs:,}, "
            f"cap={plan.settings.max_designs:,})"
        )
    elif all(est.remaining_passing_needed == 0 for est in plan.per_target.values()):
        pool_designs = max(
            existing_designs,
            min(est.existing_backbones for est in plan.per_target.values()),
        )
        lines.append(
            f"Adaptive decision: pilot pool ({pool_designs:,} designs) "
            f"already meets target ({plan.effective_total_designs:,} designs; "
            f"target passing={plan.settings.target_passing_designs:,}); "
            "skipping Stage 2 generation"
        )
    else:
        gov = plan.per_target[plan.governing_target]
        lines.append(
            f"Adaptive decision: reached max_designs cap "
            f"({plan.effective_total_designs:,} of {plan.settings.max_designs:,} max "
            f"designs; {gov.passing_designs:,}/{plan.settings.target_passing_designs:,} "
            f"passing for '{plan.governing_target}', "
            f"shortfall={gov.remaining_passing_needed:,}); skipping Stage 2 generation"
        )
    lines.append(f"Saved adaptive budget summary to {receipt_path}")
    return "\n".join(lines)
