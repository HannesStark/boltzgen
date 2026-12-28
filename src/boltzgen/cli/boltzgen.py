#!/usr/bin/env python3
"""
This script orchestrates work. It sets up an output directory with yaml files of pipeline steps that need to be run, and launches processes that run the pipeline steps.

Mainly it:
1) **Writes to yaml files** when `configure_command(...)` is executed
   - For each `PipelineStep`, the resolved Hydra config is written to
     `OUTPUT/config/<step>.yaml`.
   - A manifest `OUTPUT/steps.yaml` is also written, listing the enabled steps
     and their config files in execution order.

2) **Executes from YAML** when `execute_command(...)` is executed
   - By default, each step is instantiated in-process and its `Task.run(...)`
     method is called directly, reusing loaded Boltz models across compatible
     steps (such as `folding` and `design_folding`).
   - If `--subprocess` is specified, each step is instead launched as a
     separate subprocess (`python main.py <config.yaml>`).

The actual code that is exectued in each pipeline step is found in `main.py` which a wrapper for running the .run() function of our `Task` class.
If you run the pipeline (for example via `boltzgen run design_spec.yaml ...`) then this function reads the yaml files of the individual pipeline steps and executes the pipeline steps.

The possible tasks (and code files you want to inspect to understand what they are running):
    - Predict src/boltzgen/task/predict/predict.py (GPU: Running BoltzGen diffusion, inverse folding, refolding, designfolding, or affinity prediction)
    - Analyze src/boltzgen/task/analyze/analyze.py (CPU: Compute CPU Metrics and aggregate metrics from GPU steps)
    - Filter src/boltzgen/task/filter/filter.py (CPU: Very fast (20s) computes ranking and writes final output files)
"""

from boltzgen.utils.quiet import quiet_startup

quiet_startup()

import collections
import huggingface_hub
import huggingface_hub.constants
import argparse
from dataclasses import dataclass
import gc
import json
import shlex
import subprocess
import os
import time
import math
import pickle  # noqa: E402
import re
import shutil
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml

from boltzgen.data.parse.table import read_metrics_table  # noqa: E402
import hydra
import omegaconf
import torch
from rdkit import Chem  # noqa: E402
from boltzgen.data.parse.yaml import load_yaml  # noqa: E402

from boltzgen.cli.adaptive_budget import (
    ADAPTIVE_BUDGET_FILENAME,
    ADAPTIVE_FILTER_CONFIG_NAME,
    DEFAULT_ADAPTIVE_CONFIDENCE,
    DEFAULT_MAX_DESIGNS,
    DEFAULT_NUM_DESIGNS,
    DEFAULT_PILOT_DESIGNS,
    DEFAULT_TARGET_PASSING_DESIGNS,
    adaptive_settings_from_meta,
    apply_managed_stage2_reuse,
    apply_stage2_adaptive_configs,
    build_adaptive_fingerprint_inputs,
    ensure_clean_adaptive_output_dir,
    evaluate_pilot_and_plan_budget,
    format_adaptive_summary,
    hash_fingerprint_inputs,
    load_matching_resolved_budget,
    match_partial_reuse_receipt,
    recover_interrupted_stage2_handoff,
    resolve_adaptive_budget_settings,
    resolve_adaptive_diffusion_batch_size,
    validate_adaptive_analysis_config,
    validate_adaptive_design_config,
    validate_adaptive_inverse_folding_config,
    validate_design_sparse_cap,
    validate_existing_inverse_fold_layout,
    validate_managed_stage2_reuse,
    validate_reuse_artifact_compatibility,
    validate_skip_existing_kind,
    validate_step_matches_resolved_inputs,
)
from boltzgen.data import const
from boltzgen.data.mol import load_canonicals
from boltzgen.data.parse.schema import YamlDesignParser
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.task.task import Task
from importlib.metadata import PackageNotFoundError, version as pkg_version

### Paths and constants ####
# Get the path to the project root (where main.py and configs/ are located)
# Since we're now in src/boltzgen/, we need to go up 3 levels
path_to_script = Path(__file__)
project_root = (
    path_to_script.parent.parent
)  # Go up from src/boltzgen/cli to project root
config_dir = project_root / "resources/config"
main_script = project_root / "resources/main.py"

step_names = [
    "design",
    "inverse_folding",
    "design_folding",
    "folding",
    "affinity",
    "esmfold2_scoring",
    "analysis",
    "filtering",
]

### Protocol-specific configuration overrides (which can be overridden by user) ####
protocol_configs = {
    "protein-anything": {},  # base config corresponds to protein-anything
    "peptide-anything": {
        # Note that in inverse folding step we also avoid cysteines by default; this is implemented elsewhere.
        "analysis": ["largest_hydrophobic=false", "largest_hydrophobic_refolded=false"],
        "filtering": [
            "filter_cysteine=true",
            "alpha=0.01",
            "refolding_rmsd_threshold=2",
        ],
    },
    "protein-small_molecule": {
        "analysis": ["affinity_metrics=true"],
        "filtering": ["use_affinity=true"],
    },
    "nanobody-anything": {
        "analysis": [
            "largest_hydrophobic=false",
            "largest_hydrophobic_refolded=false",
            "liability_modality=antibody",
        ],
        "filtering": ["filter_cysteine=true", "modality=antibody"],
    },
    "antibody-anything": {
        "analysis": [
            "largest_hydrophobic=false",
            "largest_hydrophobic_refolded=false",
            "liability_modality=antibody",
        ],
        "filtering": ["filter_cysteine=true", "modality=antibody"],
    },
    "protein-redesign": {
        "esmfold2_scoring": ["scoring_mode=redesign"],
        # For redesigning/optimizing existing proteins (e.g., symmetric dimers)
        # where all chains may have designed residues. Skips design_folding and
        # uses design_mask (not chain_design_mask) for target/template definition.
        "folding": ["data.design_mask_templates=true"],
        "analysis": ["use_design_mask_for_target=true"],
        "filtering": [
            "esmfold2_redesign=true",
            "metrics_override={design_ptm: null, plip_hbonds_refolded: null, plip_saltbridge_refolded: null, delta_sasa_refolded: null, plip_hbonds: null, plip_saltbridge: null, delta_sasa_original: null, esmfold2_score: 1, neg_filter_rmsd_design: 4}",
        ],
    },
}
assert all(
    step_name in step_names for cfg in protocol_configs.values() for step_name in cfg
)


### Model checkpoints and other artifacts ####
ARTIFACTS: dict[str, tuple[str, str]] = {
    "design-diverse": (
        "huggingface:boltzgen/boltzgen-1:boltzgen1_diverse.ckpt",
        "model",
    ),
    "design-adherence": (
        "huggingface:boltzgen/boltzgen-1:boltzgen1_adherence.ckpt",
        "model",
    ),
    "inverse-fold": (
        "huggingface:boltzgen/boltzgen-1:boltzgen1_ifold.ckpt",
        "model",
    ),
    "solublempnn": (
        "https://files.ipd.uw.edu/pub/ligandmpnn/solublempnn_v_48_020.pt",
        "model",
    ),
    "folding": (
        "huggingface:boltzgen/boltzgen-1:boltz2_conf_final.ckpt",
        "model",
    ),
    "affinity": ("huggingface:boltzgen/boltzgen-1:boltz2_aff.ckpt", "model"),
    "moldir": ("huggingface:boltzgen/inference-data:mols.zip", "dataset"),
}


SOLUBLEMPNN_SHA256 = "7af52d090172c230c7f0e9d21e02203f6b3a38b16db58d3c7a3960e0a9a6e31a"


class _TrackExplicitNumDesigns(argparse.Action):
    """Record explicit --num_designs usage while preserving default=10000."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, "_num_designs_explicit", True)


### CLI arguments ###
def add_configure_arguments(
    parser: argparse.ArgumentParser, *, output_required: bool = False
) -> None:
    # General configuration options
    p = parser.add_argument_group("general configuration")
    p.add_argument(
        "--protocol",
        type=str,
        choices=list(protocol_configs.keys()),
        default="protein-anything",
        help="Protocol to use for the design. This determines default settings and in some cases what steps "
        "are run. Default: %(default)s",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=output_required,
        help="Output directory for pipeline results",
    )
    p.add_argument(
        "--config",
        nargs="+",
        action="append",
        help="Override pipeline step configuration, in format <step_name> <arg1>=<value1> <arg2>=<value2> ..."
        "(example: '--config folding num_workers=4 trainer.devices=4'). Can be used multiple times.",
    )
    p.add_argument(
        "--devices",
        type=int,
        help="Number of devices to use. Default is all devices available.",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        help="Number of DataLoader worker processes.",
        default=1,
    )
    p.add_argument(
        "--config_dir",
        type=Path,
        help=f"Path to the directory of default config files. Default: %(default)s",
        default=config_dir,
    )
    p.add_argument(
        "--use_kernels",
        help="Whether to use kernels. One of 'auto', 'true', or 'false'. Default: %(default)s. "
        "If 'auto', will use kernels if the device capability is >= 8.",
        choices=["auto", "true", "false"],
        default="auto",
    )
    p.add_argument(
        "--moldir",
        type=str,
        help="Path to the moldir. Default: %(default)s",
        default=ARTIFACTS["moldir"][0],
    )
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse existing results across all steps. Generate only as many new designs are "
        "needed to achieve the specified total number of designs.",
    )

    # Design configuration options
    p = parser.add_argument_group("design")
    p.add_argument(
        "--num_designs",
        type=int,
        action=_TrackExplicitNumDesigns,
        help="Number of total designs to generate. This commonly would be something like 10,000. "
        "After generating 10,000 designs we then filter down to --budget many designs in the filter step. "
        f"Default: {DEFAULT_NUM_DESIGNS} (cannot be combined with --adaptive_budget).",
        default=DEFAULT_NUM_DESIGNS,
    )
    p.add_argument(
        "--adaptive_budget",
        action="store_true",
        default=False,
        help="Adaptively choose the total number of designs from a small pilot run. "
        "Runs --pilot_designs per input YAML first, estimates each target's hard-filter "
        "pass rate using the configured filtering rules, sets the total per-target sampling "
        "budget to reach --target_passing_designs (bounded by --min_designs and --max_designs), "
        "and reuses all pilot outputs when generating any remaining designs.",
    )
    p.add_argument(
        "--pilot_designs",
        type=int,
        default=None,
        help="Number of pilot designs per input YAML to generate in stage 1 when --adaptive_budget "
        f"is enabled (typically 500 to 1,000). Default: {DEFAULT_PILOT_DESIGNS}.",
    )
    p.add_argument(
        "--target_passing_designs",
        type=int,
        default=None,
        help="Target number of unique hard-filter-passing designs per input YAML before ranking "
        "and diversity selection when --adaptive_budget is enabled. "
        f"Default: {DEFAULT_TARGET_PASSING_DESIGNS}.",
    )
    p.add_argument(
        "--min_designs",
        type=int,
        default=None,
        help="Minimum total number of designs per input YAML when --adaptive_budget is enabled. "
        "Default: --pilot_designs.",
    )
    p.add_argument(
        "--max_designs",
        type=int,
        default=None,
        help="Maximum total number of designs per input YAML when --adaptive_budget is enabled. "
        f"Default: {DEFAULT_MAX_DESIGNS}.",
    )
    p.add_argument(
        "--adaptive_confidence",
        type=float,
        default=None,
        help="One-sided confidence level in [0.5, 1.0) for the Wilson score lower bound on "
        "the pilot pass rate when --adaptive_budget is enabled (0.5 uses the raw point "
        f"estimate; 0.95 is a conservative 95%% lower bound). Default: {DEFAULT_ADAPTIVE_CONFIDENCE}.",
    )
    p.add_argument(
        "--diffusion_batch_size",
        type=int,
        default=None,
        help="Number of diffusion samples to generate per trunk run. If not specified, "
        "this defaults to 1 if --num_designs (or --pilot_designs with --adaptive_budget) "
        "is less than 100, and 10 otherwise (falling back to 1 under --adaptive_budget if "
        "batch size 10 cannot fit within --max_designs). Note that for design tasks that "
        "randomly sample the binder length (or use randomness in other ways), all designs "
        "generated in the same batch will share the same length. Having a large diffusion "
        "batch size compared to the total number of designs to generate will therefore not "
        "evenly sample the possible lengths.",
    )
    p.add_argument(
        "--design_checkpoints",
        type=str,
        nargs="+",
        help="Path to the boltzgen checkpoint(s). One or more checkpoints are supported. Just specifying an individual path here will work."
        "Each will be used for an equal fraction of the designs. By default, two checkpoints are used. "
        "Default: %(default)s",
        default=[
            ARTIFACTS["design-diverse"][0],
            ARTIFACTS["design-adherence"][0],
        ],
    )
    p.add_argument(
        "--step_scale",
        type=str,
        help="Fixed step scale to use (e.g. 1.8). Default is to use a schedule",
        default=None,
    )
    p.add_argument(
        "--noise_scale",
        type=str,
        help="Fixed noise scale to use (e.g. 0.98). Default is to use a schedule",
        default=None,
    )

    # Inverse folding configuration options
    p = parser.add_argument_group("inverse folding")
    p.add_argument(
        "--skip_inverse_folding",
        action="store_true",
        help="Skip inverse folding step",
    )
    p.add_argument(
        "--inverse_fold_num_sequences",
        type=int,
        help="Number of sequences per backbone to generate in the inverse fold step. Default: %(default)s",
        default=1,
    )
    p.add_argument(
        "--inverse_fold_checkpoint",
        type=str,
        help="BoltzIF checkpoint, used for protein-small_molecule or with --inverse_fold_model boltzif. Default: %(default)s",
        default=ARTIFACTS["inverse-fold"][0],
    )
    p.add_argument(
        "--inverse_fold_model",
        choices=["boltzif", "solublempnn"],
        default=None,
        help="Inverse-folding model. Default: boltzif for protein-small_molecule, "
        "solublempnn otherwise. protein-small_molecule requires boltzif.",
    )
    p.add_argument(
        "--solublempnn_checkpoint",
        default=ARTIFACTS["solublempnn"][0],
        help="SolubleMPNN checkpoint (local path or Hugging Face artifact). By default, downloads and caches the upstream v_48_020 weights.",
    )
    p.add_argument(
        "--solublempnn_sampling_temperature",
        type=float,
        default=0.1,
        help="Positive SolubleMPNN sampling temperature. Default: %(default)s",
    )
    p.add_argument(
        "--inverse_fold_avoid",
        type=str,
        default=None,
        help="Disallowed residues as a string of one letter amino acid codes, e.g. 'KEC'. "
        "This is implemented at the inverse fold step, so it only affects results if inverse folding is "
        "enabled. Default: none for protein design, 'C' for peptide and antibody/nanobody design. Pass an empty list if you want Cysteins to be generated if you are using antibody/nanobody/peptide protocol",
    )
    p.add_argument(
        "--only_inverse_fold",
        action="store_true",
        help="Skip design step and only run inverse folding. Requires a fully specified structure.",
    )

    # Folding and affinity prediction configuration options
    p = parser.add_argument_group("folding and affinity prediction")
    p.add_argument(
        "--esmfold2_python",
        default=os.environ.get("BOLTZGEN_ESMFOLD2_PYTHON"),
        help="Optional ESMFold2 interpreter override. By default BoltzGen prepares its runtime automatically.",
    )
    p.add_argument(
        "--esmfold2_acceleration",
        choices=["auto", "fused", "off"],
        default="auto",
        help="ESMFold2 acceleration: auto preserves native numerics; fused also enables native BF16 kernels; off disables acceleration.",
    )
    p.add_argument(
        "--folding_checkpoint",
        type=str,
        help="Path to the folding checkpoint. Default: %(default)s",
        default=ARTIFACTS["folding"][0],
    )
    p.add_argument(
        "--affinity_checkpoint",
        type=str,
        help="Path to the affinity predictor checkpoint. Default: %(default)s",
        default=ARTIFACTS["affinity"][0],
    )

    # Filtering configuration options
    p = parser.add_argument_group("filtering")
    p.add_argument(
        "--budget",
        type=int,
        help="How many designs should be in the final diversity optimized set. This is used in the filtering step.",
        default=30,
    )
    p.add_argument(
        "--alpha",
        type=float,
        help="Trade-off for sequence diversity selection: 0.0=quality-only, 1.0=diversity-only. Default is "
        "0.01 (peptide-anything protocol) or 0.001 (other protocols).",
        default=None,
    )
    p.add_argument(
        "--filter_biased",
        choices=["true", "false"],
        help="Remove amino-acid composition outliers (default caps on ALA/GLY/GLU/LEU/VAL). Default: true.",
        default=None,
    )
    p.add_argument(
        "--metrics_override",
        nargs="+",
        help="Per-metric inverse-importance weights for ranking. "
        "Format: metric_name=weight (e.g., plip_hbonds_refolded=4 delta_sasa_refolded=2). "
        "A larger value down-weights that metric's rank. Use 'metric_name=none' to remove a metric.",
        default=None,
    )
    p.add_argument(
        "--additional_filters",
        nargs="+",
        help="Extra hard filters. Format: feature>threshold or feature<threshold "
        "(e.g., 'design_ALA>0.3' 'design_GLY<0.2'). Use '>' if higher is better, '<' if lower is better. "
        "Make sure to single-quote the strings so your shell doesn't get confused by < and > characters.",
        default=None,
    )
    p.add_argument(
        "--size_buckets",
        nargs="+",
        help="Optional constraint for maximum number of designs in size ranges. "
        "Format: min-max:count (e.g., 10-20:5 20-30:10 30-40:5).",
        default=None,
    )
    p.add_argument(
        "--refolding_rmsd_threshold",
        type=float,
        help="Threshold used for RMSD-based filters (lower is better).",
        default=None,
    )


def add_models_download_options(p: argparse.ArgumentParser) -> None:
    p = p.add_argument_group("model and data download options")
    p.add_argument(
        "--force_download",
        help="Force a (re)-download of models and data.",
        action="store_true",
        default=False,
    )
    p.add_argument(
        "--models_token",
        type=str,
        help="Secret token to use for our models hosting service (Hugging Face). Default: %(default)s",
        default=os.environ.get("HF_TOKEN"),
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Directory for Boltz models and data. Default: ~/.cache. "
        "ESM checkpoints use HF_HOME/HF_HUB_CACHE; the ESM runtime uses UV_CACHE_DIR.",
        default=None,
    )


def add_execute_core_arguments(p: argparse.ArgumentParser) -> None:
    p = p.add_argument_group("execution options")
    p.add_argument(
        "--no_subprocess",
        dest="subprocess",
        action="store_false",
        help="Run every step in the main process. Will cause issues when devices >1.",
        default=None,
    )
    p.add_argument(
        "--subprocess",
        dest="subprocess",
        action="store_true",
        help="Force running each step in a separate Python subprocess instead of "
        "in-process single-device execution.",
        default=None,
    )
    p.add_argument(
        "--steps",
        nargs="+",
        choices=step_names,
        help="Run only the specified pipeline steps (default: run all steps)",
    )


def build_run_parser(subparsers) -> argparse.ArgumentParser:
    run_parser = subparsers.add_parser(
        "run",
        description="Boltzgen binder design pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Run the binder design pipeline",
        epilog=__doc__,
    )
    group = run_parser.add_argument_group("design specification")
    group.add_argument(
        "design_spec",
        nargs="+",
        type=Path,
        help="Path(s) to design specification YAML file(s), or a directory containing prepared configs",
    )
    add_configure_arguments(run_parser, output_required=False)
    add_execute_core_arguments(run_parser)
    add_models_download_options(run_parser)
    return run_parser


def build_execute_parser(subparsers) -> argparse.ArgumentParser:
    execute_parser = subparsers.add_parser(
        "execute",
        description="Execute a pre-configured pipeline from a directory of config files",
        help="Run pipeline from pre-generated configuration files",
    )
    execute_parser.add_argument(
        "output",
        type=Path,
        help="Directory containing pre-configured pipeline files (generated by 'configure' command)",
    )
    add_execute_core_arguments(execute_parser)
    return execute_parser


def build_configure_parser(subparsers) -> argparse.ArgumentParser:
    configure_parser = subparsers.add_parser(
        "configure",
        description="Generate resolved pipeline configuration files without executing steps",
        help="Create configuration files for later execution",
    )
    group = configure_parser.add_argument_group("design specification")
    group.add_argument(
        "design_spec",
        nargs="+",
        type=Path,
        help="Path(s) to design specification YAML file(s)",
    )

    group = configure_parser.add_argument_group("steps to configure")
    group.add_argument(
        "--steps",
        nargs="+",
        choices=step_names,
        help="Configure only the specified pipeline steps (default: all steps)",
    )

    add_configure_arguments(configure_parser, output_required=True)
    add_models_download_options(configure_parser)

    configure_parser.set_defaults(subprocess=False)

    return configure_parser


def build_download_parser(subparsers) -> argparse.ArgumentParser:
    download_parser = subparsers.add_parser(
        "download",
        help="Download boltzgen model weights and supporting assets",
    )
    group = download_parser.add_argument_group(
        "artifacts to download (positional argument)"
    )
    group.add_argument(
        "artifacts",
        nargs="+",
        default=[],
        choices=sorted(ARTIFACTS.keys()) + ["all"],
        help="Subset of artifacts to download, or 'all' to download all artifacts.",
    )
    add_models_download_options(download_parser)
    return download_parser


def build_check_parser(subparsers) -> argparse.ArgumentParser:
    check_parser = subparsers.add_parser(
        "check",
        description="Check design specification files for validity and optionally output mmCIF",
        help="Validate design specification files",
    )
    check_parser.add_argument(
        "design_spec",
        nargs="+",
        type=Path,
        help="Path(s) to design specification YAML file(s)",
    )
    check_parser.add_argument(
        "--output",
        type=Path,
        help="Output directory to write mmCIF files (optional)",
    )
    check_parser.add_argument(
        "--moldir",
        type=str,
        help="Path to the moldir. Default: %(default)s",
        default=ARTIFACTS["moldir"][0],
    )

    add_models_download_options(check_parser)
    return check_parser


def build_merge_parser(subparsers) -> argparse.ArgumentParser:
    merge_parser = subparsers.add_parser(
        "merge",
        description="Merge multiple BoltzGen output directories so filtering can be rerun on the combined set.",
        help="Combine finished pipeline outputs into a single directory",
    )
    merge_parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="Paths to completed BoltzGen output directories (results of 'run' or 'execute')",
    )
    merge_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination directory for the merged outputs",
    )
    merge_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignored: kept temporarily for backwards compatibility. In all cases, the destination data is overwritten.",
    )
    return merge_parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boltzgen",
        description="Boltzgen command line interface",
    )

    # Support: boltzgen -v / --version
    def get_package_version() -> str:
        try:
            return pkg_version("boltzgen")
        except PackageNotFoundError:
            return "unknown"

    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"boltzgen {get_package_version()}",
        help="Print version and exit",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_run_parser(subparsers)
    build_configure_parser(subparsers)
    build_execute_parser(subparsers)
    build_download_parser(subparsers)
    build_check_parser(subparsers)
    build_merge_parser(subparsers)
    return parser


#### Commands ####
def run_command(args: argparse.Namespace) -> None:
    """
    Run the **complete binder design pipeline** end-to-end by running:
        1. `configure_command(args)` – generates the per-step YAML configurations.
        2. `execute_command(args)` – launches each pipeline step based on those YAMLs.

    Typical CLI usage:
        $ boltzgen run path/to/design.yaml --output out_dir --protocol protein-anything
    """
    # Validate required arguments for running from design specs
    if not args.output:
        print("No output directory specified. Exiting.", file=sys.stderr)
        sys.exit(2)

    from boltzgen.task.esmfold2.runtime import resolved_python_cache

    with resolved_python_cache():
        print("\n=== Configuring pipeline ===")
        configure_command(args)

        print("\n=== Executing pipeline ===")
        execute_command(args)


def download_command(args: argparse.Namespace) -> list[Path]:
    """
    Download model checkpoints and molecule data from their configured sources.

    Parameters
    ----------
    args.artifacts : list[str]
        List of artifact keys to download, or `["all"]` to fetch all available assets.
    args.models_token : str
        Optional authentication token for private model access (default: env var `HF_TOKEN`).
    args.cache : Path
        Cache directory for storing downloaded artifacts.

    Returns
    -------
    list[Path]
        Local file paths of successfully downloaded artifacts.

    Usually this is executed by `boltzgen run ...` but it can be used like:
        $ boltzgen download all
        $ boltzgen download design-diverse inverse-fold
    """
    selections = sorted(set(args.artifacts))
    if "all" in selections:
        selections = list(ARTIFACTS.keys())

    download_paths: list[Path] = []
    for name in selections:
        artifact, repo_type = ARTIFACTS[name]
        resolved_path = get_artifact_path(args, artifact, repo_type=repo_type)
        print(f"Downloading {name} to {resolved_path}")
        download_paths.append(resolved_path)

    return download_paths


def _resolve_inverse_fold_model(args: argparse.Namespace) -> str:
    """Validate inverse-fold settings before loading any pipeline artifacts."""
    if args.only_inverse_fold and args.skip_inverse_folding:
        raise ValueError(
            "--only_inverse_fold cannot be combined with --skip_inverse_folding"
        )
    protocol = args.protocol
    if protocol not in protocol_configs:
        raise ValueError(
            f"Invalid protocol: {protocol}. Valid protocols: {list(protocol_configs.keys())}"
        )

    inverse_fold_model = args.inverse_fold_model or (
        "boltzif" if protocol == "protein-small_molecule" else "solublempnn"
    )
    if protocol == "protein-small_molecule" and inverse_fold_model != "boltzif":
        raise ValueError(
            "protein-small_molecule requires BoltzIF because SolubleMPNN does "
            "not condition on the ligand. Remove --inverse_fold_model solublempnn "
            "or select --inverse_fold_model boltzif."
        )
    use_solublempnn = inverse_fold_model == "solublempnn"
    if use_solublempnn and (args.only_inverse_fold or not args.skip_inverse_folding):
        temperature = args.solublempnn_sampling_temperature
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "SolubleMPNN sampling temperature must be finite and positive"
            )
        canonical_letters = {
            const.prot_token_to_letter[residue] for residue in const.canonical_tokens
        }
        if not set(args.inverse_fold_avoid or "") < canonical_letters:
            raise ValueError(
                "SolubleMPNN --inverse_fold_avoid must use canonical amino-acid "
                "letters and leave at least one amino acid allowed"
            )
    return inverse_fold_model


def _required_pre_filter_steps(
    protocol: str, *, skip_inverse_folding: bool
) -> List[str]:
    """Return the ordered pre-filtering steps required for adaptive estimation."""
    required = ["design"]
    if not skip_inverse_folding:
        required.append("inverse_folding")
    required.append("folding")
    if protocol in ["protein-anything", "protein-small_molecule"]:
        required.append("design_folding")
    if protocol == "protein-small_molecule":
        required.append("affinity")
    else:
        required.append("esmfold2_scoring")
    required.append("analysis")
    return required


def configure_command(args: argparse.Namespace) -> None:
    """
    Generate **resolved per-step YAML configuration files** for the binder-design pipeline.

    This command constructs a `BinderDesignPipeline` from user and protocol parameters,
    validates design specifications, and writes out all configuration files required for running the pipeline. It does NOT run the pipeline.

    Outputs
    -------
    * `<output_dir>/config/<step>.yaml` — fully resolved config for each pipeline step.
    * `<output_dir>/steps.yaml` — manifest of steps and config file paths.

    This stage prepares the YAMLs used by `execute_command(...)`. Fresh polymer
    runs also prepare the isolated ESM runtime and check CUDA availability;
    they do not load model weights or run inference here.

    Usually this is executed by `boltzgen run ...` but it can be used like:
        $ boltzgen configure path/to/design.yaml --output out_dir --protocol peptide-anything
    """
    _resolve_inverse_fold_model(args)
    user_config_args_by_step = parse_config_args(
        {}, getattr(args, "config", None), step_names
    )
    adaptive_settings = resolve_adaptive_budget_settings(
        args,
        user_config_args_by_step.get("design", []),
        user_config_args_by_step=user_config_args_by_step,
    )
    output_dir = args.output
    required_pre_filter = (
        _required_pre_filter_steps(
            args.protocol, skip_inverse_folding=args.skip_inverse_folding
        )
        if adaptive_settings is not None
        else []
    )
    missing_requested_steps: List[str] = []
    if adaptive_settings is not None and args.steps is not None:
        requested_steps = set(args.steps)
        missing_requested_steps = [
            s for s in required_pre_filter if s not in requested_steps
        ]
        if missing_requested_steps:
            if "design" in requested_steps:
                raise ValueError(
                    f"--adaptive_budget requires all pre-filtering steps whenever "
                    f"'design' is configured for protocol '{args.protocol}'; missing: "
                    f"{', '.join(missing_requested_steps)} (to re-run only 'design' on "
                    "an already resolved directory, use 'boltzgen execute <dir> --steps design')"
                )
            if not args.reuse or not (output_dir / ADAPTIVE_BUDGET_FILENAME).is_file():
                raise ValueError(
                    f"--adaptive_budget requires all pre-filtering steps for protocol "
                    f"'{args.protocol}'; missing: {', '.join(missing_requested_steps)}"
                )

    # Setup output directory
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {output_dir}")
        if adaptive_settings is not None and not args.reuse:
            ensure_clean_adaptive_output_dir(output_dir)
    else:
        print(f"Creating output directory: {output_dir}")
        output_dir.mkdir(parents=True)

    moldir = get_artifact_path(args, args.moldir, repo_type="dataset")
    mols = load_canonicals(moldir=moldir)
    check_design_specs(args, moldir, mols)

    pipeline = BinderDesignPipeline(args, moldir)
    adaptive_resolved_receipt: Optional[Dict[str, Any]] = None
    adaptive_fingerprint: Optional[str] = None
    adaptive_fp_inputs: Optional[Dict[str, Any]] = None
    effective_diffusion_batch_size = 1
    effective_sequences_per_backbone = 1
    if adaptive_settings is not None:
        effective_diffusion_batch_size = pipeline.diffusion_batch_size
        effective_sequences_per_backbone = pipeline.sequences_per_backbone
        filter_cfg = pipeline.filtering_step.get_config()

        if missing_requested_steps:
            # Non-design partial --steps reuse (e.g. --steps filtering or
            # --steps analysis filtering): match directly against adaptive_budget.json.
            enabled_set = set(args.steps)
            enabled_step_configs = {
                step.name: step.get_config()
                for step in pipeline.steps
                if step.name in enabled_set
            }
            if "inverse_folding" in enabled_step_configs:
                validate_adaptive_inverse_folding_config(
                    enabled_step_configs["inverse_folding"]
                )
            validate_adaptive_analysis_config(enabled_step_configs.get("analysis"))
            adaptive_resolved_receipt = match_partial_reuse_receipt(
                output_dir=output_dir,
                settings=adaptive_settings,
                design_specs=args.design_spec,
                filter_config=filter_cfg,
                enabled_step_configs=enabled_step_configs,
                requested_diffusion_batch_size=args.diffusion_batch_size,
            )
            if adaptive_resolved_receipt is None:
                raise ValueError(
                    f"--adaptive_budget requires all pre-filtering steps for protocol "
                    f"'{args.protocol}' when no matching resolved adaptive_budget.json "
                    f"exists; missing: {', '.join(missing_requested_steps)} (or omit "
                    "--adaptive_budget to re-filter existing designs under new thresholds)"
                )
            adaptive_fingerprint = str(adaptive_resolved_receipt["config_fingerprint"])
            saved_fp_inputs = adaptive_resolved_receipt.get("config_fingerprint_inputs")
            adaptive_fp_inputs = (
                dict(saved_fp_inputs) if isinstance(saved_fp_inputs, dict) else None
            )
            saved_params = adaptive_resolved_receipt.get("parameters", {})
            effective_diffusion_batch_size = int(
                saved_params.get("diffusion_batch_size", effective_diffusion_batch_size)
            )
            effective_sequences_per_backbone = int(
                saved_params.get(
                    "sequences_per_backbone", effective_sequences_per_backbone
                )
            )
            if not args.skip_inverse_folding:
                validate_existing_inverse_fold_layout(
                    raw_design_dir=output_dir / "intermediate_designs",
                    if_design_dir=output_dir / "intermediate_designs_inverse_folded",
                    yaml_paths=[str(s) for s in args.design_spec],
                    sequences_per_backbone=effective_sequences_per_backbone,
                )
        else:
            step_configs = {step.name: step.get_config() for step in pipeline.steps}
            design_cfg = step_configs["design"]
            yaml_paths, effective_diffusion_batch_size, _ = (
                validate_adaptive_design_config(design_cfg, adaptive_settings)
            )
            if_cfg = step_configs.get("inverse_folding")
            effective_sequences_per_backbone = validate_adaptive_inverse_folding_config(
                if_cfg
            )
            analysis_cfg = step_configs.get("analysis")
            validate_adaptive_analysis_config(analysis_cfg)

            if args.reuse and if_cfg is not None:
                raw_design_dir = Path(
                    str(omegaconf.OmegaConf.select(design_cfg, "output"))
                )
                if_design_dir = Path(str(omegaconf.OmegaConf.select(if_cfg, "output")))
                validate_existing_inverse_fold_layout(
                    raw_design_dir=raw_design_dir,
                    if_design_dir=if_design_dir,
                    yaml_paths=yaml_paths,
                    sequences_per_backbone=effective_sequences_per_backbone,
                )

            adaptive_fp_inputs = build_adaptive_fingerprint_inputs(
                adaptive_settings, filter_cfg, step_configs
            )
            adaptive_fingerprint = hash_fingerprint_inputs(adaptive_fp_inputs)
            if args.reuse:
                analysis_skips = bool(
                    omegaconf.OmegaConf.select(
                        analysis_cfg, "data.skip_existing", default=False
                    )
                    if analysis_cfg is not None
                    else False
                )
                validate_reuse_artifact_compatibility(
                    output_dir,
                    adaptive_fp_inputs,
                    analysis_skips_existing=analysis_skips,
                )
                max_batches = (
                    adaptive_settings.max_designs // effective_diffusion_batch_size
                )
                adaptive_resolved_receipt = load_matching_resolved_budget(
                    output_dir, adaptive_fingerprint, max_batches=max_batches
                )

        if adaptive_resolved_receipt is not None:
            decision = adaptive_resolved_receipt["decision"]
            resolved_num_designs = int(decision["selected_num_designs"])
            resolved_target_batches = int(decision["target_batches"])
            pipeline.num_batches = resolved_target_batches
            pipeline.design_target_count = resolved_num_designs
            print(
                f"Reusing previously resolved adaptive budget from "
                f"{output_dir / ADAPTIVE_BUDGET_FILENAME}: "
                f"{resolved_num_designs:,} designs ({resolved_target_batches:,} batches)"
            )

    if args.steps is not None:
        pipeline.filter_steps(args.steps)

    pipeline.pretty_print()

    resolved_batches_for_write = (
        int(adaptive_resolved_receipt["decision"]["target_batches"])
        if adaptive_resolved_receipt is not None
        else None
    )
    finalized_steps: List[Tuple[PipelineStep, omegaconf.DictConfig]] = []
    # Check that tasks can be instantiated and finalize configs once
    for step in pipeline.steps:
        step.check()
        config = step.get_config()
        if resolved_batches_for_write is not None and step.name != "filtering":
            apply_managed_stage2_reuse(
                step.name, config, target_batches=resolved_batches_for_write
            )
        if step.name == "esmfold2_scoring":
            from boltzgen.task.esmfold2.contract import (
                validate_acceleration,
                validate_scoring_mode,
            )
            from boltzgen.task.esmfold2.runtime import resolve_python

            validate_scoring_mode(
                config.get("scoring_mode", "binder"),
                config.get("scoring_target_chains"),
            )
            validate_acceleration(config.get("acceleration", "auto"))
            # Reuse can finish entirely from saved scores. Provision that run's
            # runtime only if the scoring task finds work still to compute.
            if not config.reuse:
                resolve_python(config.python, require_cuda=True)
        finalized_steps.append((step, config))

    # Make the config subdir in output
    config_dir = output_dir / "config"
    if config_dir.exists():
        # Rename it to be previous-config-XXX
        counter = 1
        while config_dir.with_name(f"previous-config-{counter}").exists():
            counter += 1
        prev_config_dir = config_dir.with_name(f"previous-config-{counter}")
        print(f"Renaming existing config directory to {prev_config_dir}")
        config_dir.rename(prev_config_dir)
    config_dir.mkdir(parents=True)

    has_design_step = any(step.name == "design" for step, _ in finalized_steps)
    if (adaptive_settings is None and has_design_step) or (
        adaptive_settings is not None and adaptive_resolved_receipt is None
    ):
        (output_dir / ADAPTIVE_BUDGET_FILENAME).unlink(missing_ok=True)

    # Save finalized step configurations and collect step info
    steps_info = []
    for step, config in finalized_steps:
        config_filename = f"{step.name}.yaml"
        config_path = config_dir / config_filename
        with open(config_path, "w") as f:
            omegaconf.OmegaConf.save(config, f)

        # Add step info for steps.yaml (use relative path from output directory)
        steps_info.append(
            {"name": step.name, "config_file": str(config_path.relative_to(output_dir))}
        )

    # Write steps.yaml file
    steps_yaml_path = output_dir / "steps.yaml"
    steps_data: Dict[str, Any] = {"steps": steps_info}
    if adaptive_settings is not None:
        if any(info["name"] == "filtering" for info in steps_info):
            filter_config_rel = str(
                (config_dir / "filtering.yaml").relative_to(output_dir)
            )
        else:
            adaptive_filter_path = config_dir / ADAPTIVE_FILTER_CONFIG_NAME
            with open(adaptive_filter_path, "w") as f:
                omegaconf.OmegaConf.save(pipeline.filtering_step.get_config(), f)
            filter_config_rel = str(adaptive_filter_path.relative_to(output_dir))

        adaptive_meta: Dict[str, Any] = {
            "enabled": True,
            "resolved": adaptive_resolved_receipt is not None,
            "pilot_designs": adaptive_settings.pilot_designs,
            "pilot_actual_designs": (
                math.ceil(
                    adaptive_settings.pilot_designs / effective_diffusion_batch_size
                )
                * effective_diffusion_batch_size
            ),
            "target_passing_designs": adaptive_settings.target_passing_designs,
            "min_designs": adaptive_settings.min_designs,
            "max_designs": adaptive_settings.max_designs,
            "confidence": adaptive_settings.confidence,
            "diffusion_batch_size": effective_diffusion_batch_size,
            "sequences_per_backbone": effective_sequences_per_backbone,
            "filter_config_file": filter_config_rel,
            "config_fingerprint": adaptive_fingerprint,
        }
        if adaptive_fp_inputs is not None:
            adaptive_meta["config_fingerprint_inputs"] = adaptive_fp_inputs
        if adaptive_resolved_receipt is not None:
            decision = adaptive_resolved_receipt["decision"]
            adaptive_meta.update(
                {
                    "selected_num_designs": int(decision["selected_num_designs"]),
                    "target_batches": int(decision["target_batches"]),
                    "effective_total_designs": int(decision["effective_total_designs"]),
                    "additional_designs": int(decision["additional_designs"]),
                    "governing_target": str(decision["governing_target"]),
                    "receipt_file": ADAPTIVE_BUDGET_FILENAME,
                }
            )
        steps_data["adaptive_budget"] = adaptive_meta

    with open(steps_yaml_path, "w") as f:
        yaml.dump(steps_data, f, default_flow_style=False, sort_keys=False)

    print(f"Configuration complete. Configs written to {config_dir}")
    print(f"Steps manifest written to {steps_yaml_path}")


def check_command(args: argparse.Namespace) -> None:
    """
    Validate **design specification YAML files** and write cif file for visualization.

    This command parses input design specs using `YamlDesignParser`, verifies structure
    integrity, highlights unresolved residues, and  outputs colored mmCIF visualizations.

    Parameters
    ----------
    args.design_spec : list[Path]
        Input YAML file(s) describing the binder design.
    args.output : Path, optional
        Directory to write mmCIF outputs (optional).
    args.moldir : str
        Path or Hugging Face reference to the molecule dataset.

    Typical CLI usage:
        $ boltzgen check path/to/design.yaml --output checked/

    This function does **not** execute the pipeline — it only validates inputs.
    """
    moldir = get_artifact_path(args, args.moldir, repo_type="dataset")
    mols = load_canonicals(moldir=moldir)

    if args.output:
        output_dir = args.output
        if output_dir.exists():
            if not output_dir.is_dir():
                raise ValueError(
                    f"Output path exists and is not a directory: {output_dir}"
                )
        else:
            print(f"Creating output directory: {output_dir}")
            output_dir.mkdir(parents=True)

    check_design_specs(args, moldir, mols)


def _can_run_in_process(config: omegaconf.DictConfig) -> bool:
    """Return True when a pipeline step is safe to run in-process without DDP/SLURM."""
    if bool(config.get("slurm", False)):
        return False
    trainer = config.get("trainer")
    if trainer is not None:
        num_nodes = trainer.get("num_nodes", 1)
        if num_nodes != 1:
            return False
        devices = trainer.get("devices", 1)
        if isinstance(devices, (list, tuple, omegaconf.ListConfig)):
            if len(devices) != 1:
                return False
        elif devices != 1:
            return False
    return True


def _predict_step_cache_key(config: omegaconf.DictConfig):
    """Extract the model cache key for a single-device Predict step, or None."""
    if config.get("_target_") != "boltzgen.task.predict.predict.Predict":
        return None
    if not _can_run_in_process(config):
        return None
    checkpoint = config.get("checkpoint")
    if not checkpoint:
        return None
    override = config.get("override")
    if override is not None and override.get("checkpoints"):
        return None
    from boltzgen.task.predict.predict import predict_model_cache_key

    trainer_cfg = config.get("trainer") or {}
    return predict_model_cache_key(
        checkpoint=str(checkpoint),
        use_ema=bool(config.get("use_ema", False)),
        checkpoint_diffusion_conditioning=bool(
            config.get("checkpoint_diffusion_conditioning", False)
        ),
        compile_pairformer=bool(config.get("compile_pairformer", False)),
        compile_structure=bool(config.get("compile_structure", False)),
        override=override,
        trainer_precision=trainer_cfg.get("precision"),
        trainer_accelerator=trainer_cfg.get("accelerator"),
    )


def _query_nvidia_gpus() -> List[Tuple[str, str, Tuple[int, int], float]]:
    """Query visible NVIDIA GPUs via nvidia-smi without initializing a CUDA context.

    Returns a list of ``(uuid, name, (cc_major, cc_minor), memory_mib)`` entries
    filtered by ``CUDA_VISIBLE_DEVICES`` when set.
    """
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible_raw = os.environ["CUDA_VISIBLE_DEVICES"].strip()
        if not visible_raw or visible_raw in ("-1", "NoDevFiles", "none"):
            return []
    else:
        visible_raw = None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        return []
    gpus: List[Tuple[str, str, Tuple[int, int], float]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        uuid = parts[0]
        mem_str = parts[-1]
        cc_str = parts[-2]
        name = ", ".join(parts[1:-2])
        try:
            mem_mib = float(mem_str)
            cc_parts = cc_str.split(".")
            cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
        except ValueError:
            continue
        gpus.append((uuid, name, cc, mem_mib))
    if not gpus or visible_raw is None:
        return gpus
    selected: List[Tuple[str, str, Tuple[int, int], float]] = []
    for part in visible_raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token.startswith("-"):
            break
        if token.isdigit():
            idx = int(token)
            if 0 <= idx < len(gpus):
                selected.append(gpus[idx])
        else:
            for gpu in gpus:
                if gpu[0] == token or gpu[0].startswith(token):
                    selected.append(gpu)
                    break
    return selected


def _low_vram_gpu_detected(threshold_gib: float = 36.0) -> bool:
    """Return True when nvidia-smi reports a visible GPU under ``threshold_gib`` VRAM.

    Uses ``nvidia-smi`` instead of ``torch.cuda`` so the parent CLI process does
    not initialize a CUDA primary context before spawning an isolated GPU worker
    such as ``esmfold2_scoring``.
    """
    gpus = _query_nvidia_gpus()
    return bool(gpus) and min(g[3] for g in gpus) < threshold_gib * 1024.0


def _execute_steps(
    resolved_steps: List[Tuple[str, Path]],
    *,
    subprocess_mode: Optional[bool],
    stage_label: Optional[str] = None,
) -> None:
    """Execute an ordered list of pipeline steps, reusing compatible models in-process."""
    if not resolved_steps:
        return

    from boltzgen.task.predict.predict import (
        predict_model_cache,
        release_unused_cached_models,
    )

    esmfold2_indices = [
        i for i, (name, _) in enumerate(resolved_steps) if name == "esmfold2_scoring"
    ]
    last_esmfold2_idx = esmfold2_indices[-1] if esmfold2_indices else -1
    avoid_parent_cuda_before_esmfold2 = (
        subprocess_mode is None
        and last_esmfold2_idx > 0
        and _low_vram_gpu_detected()
    )
    loaded_configs: List[Optional[omegaconf.DictConfig]] = [
        omegaconf.OmegaConf.load(config_path) if subprocess_mode is not True else None
        for _, config_path in resolved_steps
    ]
    step_cache_keys = [
        _predict_step_cache_key(cfg)
        if cfg is not None
        and not (avoid_parent_cuda_before_esmfold2 and idx0 < last_esmfold2_idx)
        and (subprocess_mode is False or _can_run_in_process(cfg))
        else None
        for idx0, cfg in enumerate(loaded_configs)
    ]

    total_steps = len(resolved_steps)
    prev_progress = os.environ.get("BOLTZGEN_PIPELINE_PROGRESS")
    prev_step = os.environ.get("BOLTZGEN_PIPELINE_STEP")
    prefix = f"[{stage_label}] " if stage_label else ""
    try:
        with predict_model_cache():
            for idx0, (step_name, config_path) in enumerate(resolved_steps):
                index = idx0 + 1
                print("**************************************************")
                print(f"{prefix}Pipeline step {index} of {total_steps}: {step_name}")

                os.environ["BOLTZGEN_PIPELINE_PROGRESS"] = (
                    f"{prefix}Step {index}/{total_steps}"
                )
                os.environ["BOLTZGEN_PIPELINE_STEP"] = step_name

                cfg = loaded_configs[idx0]
                run_in_subprocess = (
                    True
                    if subprocess_mode is True
                    else (
                        False
                        if subprocess_mode is False
                        else (
                            (
                                avoid_parent_cuda_before_esmfold2
                                and idx0 < last_esmfold2_idx
                            )
                            or not _can_run_in_process(cfg)
                        )
                    )
                )

                # Retain a loaded model across steps ONLY when a subsequent
                # consecutive/later in-process Predict step uses the exact same
                # checkpoint and no GPU-heavy external subprocess (such as
                # esmfold2_scoring) runs in between.
                retain_keys = set()
                for future_idx in range(idx0 + 1, total_steps):
                    future_name = resolved_steps[future_idx][0]
                    if future_name == "esmfold2_scoring":
                        break
                    fk = step_cache_keys[future_idx]
                    if fk is not None:
                        retain_keys.add(fk)

                # Release any cached model before running a subprocess or
                # external GPU worker so the child process gets full VRAM.
                if run_in_subprocess or step_name == "esmfold2_scoring":
                    release_unused_cached_models(set())
                else:
                    current_and_future = set(retain_keys)
                    if step_cache_keys[idx0] is not None:
                        current_and_future.add(step_cache_keys[idx0])
                    release_unused_cached_models(current_and_future)
                    # Inform Predict which keys to retain *after* this step finishes.
                    from boltzgen.task.predict import predict as _predict_mod

                    if _predict_mod._ACTIVE_MODEL_CACHE is not None:
                        _predict_mod._ACTIVE_MODEL_CACHE["retain_keys"] = retain_keys

                start = time.time()
                if run_in_subprocess:
                    command = [
                        sys.executable,
                        str(main_script),
                        str(config_path),
                    ]
                    print(f"Running command: {shlex.join(command)}")
                    subprocess.check_call(command)
                else:
                    task = hydra.utils.instantiate(cfg)
                    if not isinstance(task, Task):
                        raise TypeError("Config must be an instance of Task.")
                    task.run(cfg)
                    del task
                    release_unused_cached_models(retain_keys)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                elapsed = time.time() - start
                print(
                    f"✓ {prefix}Step {step_name} completed successfully in {elapsed:.1f}s"
                )
    finally:
        if prev_progress is None:
            os.environ.pop("BOLTZGEN_PIPELINE_PROGRESS", None)
        else:
            os.environ["BOLTZGEN_PIPELINE_PROGRESS"] = prev_progress
        if prev_step is None:
            os.environ.pop("BOLTZGEN_PIPELINE_STEP", None)
        else:
            os.environ["BOLTZGEN_PIPELINE_STEP"] = prev_step


def execute_command(args: argparse.Namespace) -> None:
    """
    Execute a **pre-configured binder design pipeline** from a directory of YAML files.

    Reads the `steps.yaml` manifest written by `configure_command(...)` and executes
    each step sequentially, either in subprocesses or directly in-process.

    Options
    --------
    * `--no_subprocess` : Run in the main process instead of spawning Python subprocesses.
    * `--steps` : Restrict to specific pipeline steps.
    * `--reuse` : Skip recomputation for existing results.

    Expected directory structure (produced by `configure_command(...)`):
        output_dir/
            ├── config/
            │     ├── design.yaml
            │     ├── folding.yaml
            │     └── ...
            └── steps.yaml

    Usually this is executed by `boltzgen run ...` but it can be used like:
        $ boltzgen execute --output out_dir
    """
    config_dir = args.output

    if not config_dir.exists() or not config_dir.is_dir():
        raise FileNotFoundError(f"Configuration directory not found: {config_dir}")

    # Look for steps.yaml file
    steps_yaml_path = config_dir / "steps.yaml"
    if not steps_yaml_path.exists():
        raise FileNotFoundError(
            f"Steps manifest not found: {steps_yaml_path}. Run 'boltzgen configure' first."
        )

    # Load steps from steps.yaml
    with open(steps_yaml_path, "r") as f:
        steps_data = load_yaml(f)

    if not isinstance(steps_data, dict) or "steps" not in steps_data:
        raise ValueError(f"Invalid steps.yaml format in {steps_yaml_path}")

    # Filter steps if specific steps are requested
    enabled_steps = set(args.steps) if args.steps else None
    all_configured_steps: List[Tuple[str, Path]] = []
    resolved_steps: List[Tuple[str, Path]] = []

    for step_info in steps_data["steps"]:
        step_name = step_info["name"]
        config_filename = step_info["config_file"]
        config_path = config_dir / config_filename
        all_configured_steps.append((step_name, config_path))
        # Skip if this step is not in the enabled steps list
        if enabled_steps is not None and step_name not in enabled_steps:
            continue
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        resolved_steps.append((step_name, config_path))

    if not resolved_steps:
        if enabled_steps:
            print(f"No matching steps found for: {', '.join(enabled_steps)}")
        else:
            print(f"No steps found in {steps_yaml_path}")
        return

    subprocess_mode = getattr(args, "subprocess", None)
    adaptive_meta = steps_data.get("adaptive_budget")
    if isinstance(adaptive_meta, dict) and adaptive_meta.get("enabled"):
        step_path_map = dict(all_configured_steps)
        resolved_names = {name for name, _ in resolved_steps}

        def _load_step_cfg(name: str) -> Optional[omegaconf.DictConfig]:
            path = step_path_map.get(name)
            return omegaconf.OmegaConf.load(path) if path is not None and path.is_file() else None

        if not adaptive_meta.get("resolved", False):
            all_pre_filter_names = [
                name for name, _ in all_configured_steps if name != "filtering"
            ]
            missing_pre_filter = [
                name for name in all_pre_filter_names if name not in resolved_names
            ]
            if missing_pre_filter:
                raise ValueError(
                    "Unresolved adaptive_budget configuration requires executing all "
                    f"pre-filtering steps together; missing: {', '.join(missing_pre_filter)}"
                )

            if "design" not in step_path_map or "analysis" not in step_path_map:
                raise ValueError(
                    "Adaptive budget execution requires both 'design' and 'analysis' steps"
                )
            filter_config_rel = adaptive_meta.get("filter_config_file")
            if not filter_config_rel:
                raise ValueError(
                    f"Missing adaptive_budget.filter_config_file in {steps_yaml_path}"
                )
            filter_config_path = config_dir / str(filter_config_rel)
            if not filter_config_path.exists():
                raise FileNotFoundError(
                    f"Adaptive filter config file not found: {filter_config_path}"
                )

            adaptive_settings = adaptive_settings_from_meta(adaptive_meta)
            design_cfg = omegaconf.OmegaConf.load(step_path_map["design"])
            _, diffusion_batch_size, _ = validate_adaptive_design_config(
                design_cfg, adaptive_settings
            )
            if_cfg = _load_step_cfg("inverse_folding")
            validate_adaptive_inverse_folding_config(if_cfg)
            analysis_cfg = _load_step_cfg("analysis")
            validate_adaptive_analysis_config(analysis_cfg)
            filter_cfg = omegaconf.OmegaConf.load(filter_config_path)
            live_step_cfgs = {
                name: _load_step_cfg(name)
                for name in (
                    "design",
                    "inverse_folding",
                    "folding",
                    "design_folding",
                    "affinity",
                    "esmfold2_scoring",
                    "analysis",
                )
            }
            for s_name, s_cfg in live_step_cfgs.items():
                if s_cfg is not None:
                    validate_skip_existing_kind(s_name, s_cfg)
            live_fp_inputs = build_adaptive_fingerprint_inputs(
                adaptive_settings, filter_cfg, live_step_cfgs
            )
            live_fingerprint = hash_fingerprint_inputs(live_fp_inputs)

            configured_fp_inputs = adaptive_meta.get("config_fingerprint_inputs")
            if isinstance(configured_fp_inputs, dict):
                analysis_skips = bool(
                    omegaconf.OmegaConf.select(
                        analysis_cfg, "data.skip_existing", default=False
                    )
                    if analysis_cfg is not None
                    else False
                )
                validate_reuse_artifact_compatibility(
                    config_dir,
                    live_fp_inputs,
                    analysis_skips_existing=analysis_skips,
                    previous_fp_inputs=configured_fp_inputs,
                )

            pilot_steps = [
                (name, path) for name, path in resolved_steps if name != "filtering"
            ]
            filtering_steps = [
                (name, path) for name, path in resolved_steps if name == "filtering"
            ]

            max_batches = adaptive_settings.max_designs // diffusion_batch_size
            interrupted_receipt = load_matching_resolved_budget(
                config_dir, live_fingerprint, max_batches=max_batches
            )
            if interrupted_receipt is not None:
                print(
                    "\n=== Recovering interrupted adaptive Stage-2 handoff from "
                    f"{config_dir / ADAPTIVE_BUDGET_FILENAME} ==="
                )
                _, stage2_all_steps, needs_expansion = recover_interrupted_stage2_handoff(
                    output_dir=config_dir,
                    steps_yaml_path=steps_yaml_path,
                    steps_data=steps_data,
                    receipt=interrupted_receipt,
                )
                stage2_steps = [
                    item for item in stage2_all_steps if item[0] in resolved_names
                ]
                if needs_expansion:
                    stage2_design_path = dict(stage2_steps).get("design")
                    if stage2_design_path is not None:
                        validate_design_sparse_cap(
                            omegaconf.OmegaConf.load(stage2_design_path),
                            adaptive_settings,
                        )
                    _execute_steps(
                        stage2_steps,
                        subprocess_mode=subprocess_mode,
                        stage_label="Adaptive expand",
                    )
                elif filtering_steps:
                    _execute_steps(
                        filtering_steps,
                        subprocess_mode=subprocess_mode,
                        stage_label="Adaptive filter",
                    )
                return

            validate_design_sparse_cap(design_cfg, adaptive_settings)

            print("\n=== Adaptive sampling budget: Stage 1 (pilot) ===")
            _execute_steps(
                pilot_steps,
                subprocess_mode=subprocess_mode,
                stage_label="Adaptive pilot",
            )

            plan = evaluate_pilot_and_plan_budget(
                output_dir=config_dir,
                adaptive_meta=adaptive_meta,
                design_config_path=step_path_map["design"],
                filter_config_path=filter_config_path,
                inverse_folding_config_path=step_path_map.get("inverse_folding"),
                step_config_paths=step_path_map,
            )
            receipt_path, stage2_all_steps = apply_stage2_adaptive_configs(
                output_dir=config_dir,
                steps_yaml_path=steps_yaml_path,
                steps_data=steps_data,
                plan=plan,
            )
            print("\n" + format_adaptive_summary(plan, receipt_path))

            stage2_steps = [
                item for item in stage2_all_steps if item[0] in resolved_names
            ]
            if plan.needs_expansion:
                print(
                    f"\n=== Adaptive sampling budget: Stage 2 (expanding to "
                    f"{plan.effective_total_designs:,} total designs) ==="
                )
                _execute_steps(
                    stage2_steps,
                    subprocess_mode=subprocess_mode,
                    stage_label="Adaptive expand",
                )
            elif filtering_steps:
                _execute_steps(
                    filtering_steps,
                    subprocess_mode=subprocess_mode,
                    stage_label="Adaptive filter",
                )
            return

        # Resolved adaptive manifest: enforce managed reuse flags and canonical step
        # configs on every executed non-filtering step, and verify full live fingerprint
        # when dispatching design.
        saved_fp_inputs = adaptive_meta.get("config_fingerprint_inputs")
        saved_fp_map = saved_fp_inputs if isinstance(saved_fp_inputs, dict) else None
        for step_name, cfg_path in resolved_steps:
            if step_name != "filtering":
                step_cfg = omegaconf.OmegaConf.load(cfg_path)
                validate_managed_stage2_reuse(step_name, step_cfg)
                validate_step_matches_resolved_inputs(step_name, step_cfg, saved_fp_map)

        if "design" in resolved_names:
            adaptive_settings = adaptive_settings_from_meta(adaptive_meta)
            design_cfg = omegaconf.OmegaConf.load(step_path_map["design"])
            raw_target_batches = adaptive_meta.get("target_batches")
            resolved_target_batches = (
                int(raw_target_batches)
                if raw_target_batches is not None
                and not isinstance(raw_target_batches, bool)
                else None
            )
            validate_adaptive_design_config(
                design_cfg,
                adaptive_settings,
                is_resolved=True,
                resolved_target_batches=resolved_target_batches,
            )
            validate_design_sparse_cap(design_cfg, adaptive_settings)
            validate_adaptive_inverse_folding_config(_load_step_cfg("inverse_folding"))
            analysis_cfg = _load_step_cfg("analysis")
            validate_adaptive_analysis_config(analysis_cfg)
            filter_config_rel = adaptive_meta.get("filter_config_file")
            if not filter_config_rel:
                raise ValueError(
                    f"Missing adaptive_budget.filter_config_file in {steps_yaml_path}"
                )
            filter_config_path = config_dir / str(filter_config_rel)
            if not filter_config_path.exists():
                raise FileNotFoundError(
                    f"Adaptive filter config file not found: {filter_config_path}"
                )
            filter_cfg = omegaconf.OmegaConf.load(filter_config_path)
            live_step_cfgs = {
                name: _load_step_cfg(name)
                for name in (
                    "design",
                    "inverse_folding",
                    "folding",
                    "design_folding",
                    "affinity",
                    "esmfold2_scoring",
                    "analysis",
                )
            }
            live_fingerprint = hash_fingerprint_inputs(
                build_adaptive_fingerprint_inputs(
                    adaptive_settings, filter_cfg, live_step_cfgs
                )
            )
            expected_fp = adaptive_meta.get("config_fingerprint")
            if expected_fp and live_fingerprint != expected_fp:
                raise ValueError(
                    "Saved configuration files no longer match the resolved "
                    "adaptive_budget fingerprint in steps.yaml; re-run "
                    "'boltzgen configure ... --reuse' to re-estimate the budget, "
                    "or run 'boltzgen execute <dir> --steps filtering' to re-filter "
                    "existing designs."
                )

    _execute_steps(resolved_steps, subprocess_mode=subprocess_mode)


#### Pipeline implementation ####
@dataclass
class PipelineStep:
    name: str
    config_path: str
    args: List[str]

    def check(self):
        if self.name not in step_names:
            raise ValueError(
                f"Invalid step name: {self.name}. Available steps: {step_names}"
            )
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

    def get_config(self) -> omegaconf.DictConfig:
        config = omegaconf.OmegaConf.create({})
        config_file = omegaconf.OmegaConf.load(self.config_path)
        config = omegaconf.OmegaConf.merge(config, config_file)
        args_cfg = omegaconf.OmegaConf.from_dotlist(self.args)
        config = omegaconf.OmegaConf.merge(config, args_cfg)
        return config


class BinderDesignPipeline:
    """
    The class itself does **not** execute work or write files; instead it builds a
    structured list of `PipelineStep` objects (name + config path + dot-list args)
    corresponding to the selected protocol and user flags. Those steps are then:

    1) **Writtent to yaml files** when `configure_command(...)` is executed
       - For each `PipelineStep`, the resolved Hydra config is written to
         `OUTPUT/config/<step>.yaml`.
       - A manifest `OUTPUT/steps.yaml` is also written, listing the enabled steps
         and their config files in execution order.

    2) **Executed from YAML** when `execute_command(...)` is executed
       - Each step is launched **as a subprocess** (`python main.py <config.yaml>`)
         unless `--no_subprocess` is set (not the default).
       - If `--no_subprocess` is specified, the config is instantiated in-process
         and the `Task.run(...)` method is called directly.

    The actual code that is exectued in each pipeline step is found in `main.py` which a wrapper for running the .run() function of our `Task` class.
    If you run the pipeline (for example via `boltzgen run design_spec.yaml ...`) then this function reads the yaml files of the individual pipeline steps and executes the pipeline steps.

    The possible tasks are:
        - Predict src/boltzgen/task/predict/predict.py (GPU: Running BoltzGen diffusion, inverse folding, refolding, designfolding, or affinity prediction)
        - Analyze src/boltzgen/task/analyze/analyze.py (CPU: Compute CPU Metrics and aggregate metrics from GPU steps)
        - Filter src/boltzgen/task/filter/filter.py (CPU: Very fast (20s) computes ranking and writes final output files)

    Usage
    -----
    The class is constructed inside `configure_command(...)` and `run_command(...)`,
    not usually called directly by end users.

    Attributes
    ----------
    steps : list[PipelineStep]
        The ordered list of configured steps. Each entry carries the
        `name`, a `config_path` (base template under `--config_dir`), and a
        list of Hydra **dot-list** overrides that will be merged and written to YAML
        by `configure_command(...)`.

    Methods
    -------
    filter_steps(enabled_steps: list[str]) -> None
        Restrict the pipeline to a subset of steps (used by `--steps ...`).

    Notes
    -----
    * Subprocess execution sets environment variables
      `BOLTZGEN_PIPELINE_PROGRESS` and `BOLTZGEN_PIPELINE_STEP` for downstream
      logging/UX.
    * The pipeline distinguishes *where* configurations are **written** (in
      `configure_command`) from **how** they are **executed** (in `execute_command`).
      This separation makes it easy to tweak or re-run any step by editing the
      generated YAMLs.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        moldir: Path,
    ):
        protocol = args.protocol
        use_solublempnn = _resolve_inverse_fold_model(args) == "solublempnn"

        # Handle use_kernels argument without initializing a parent CUDA primary
        # context during configuration (so low-VRAM subprocess workers like
        # esmfold2_scoring get 100% of GPU VRAM).
        is_rocm = getattr(torch.version, "hip", None) is not None
        nv_gpus = (
            _query_nvidia_gpus()
            if (not is_rocm and not torch.cuda.is_initialized())
            else []
        )
        if nv_gpus:
            device_capability = nv_gpus[0][2]
        else:
            device_capability = (
                torch.cuda.get_device_capability()
                if torch.cuda.is_available()
                else (0, 0)
            )
        use_kernels = None
        if args.use_kernels == "auto":
            use_kernels = (not is_rocm) and device_capability[0] >= 8
        elif args.use_kernels == "true":
            use_kernels = True
        elif args.use_kernels == "false":
            use_kernels = False
        else:
            raise ValueError(f"Invalid use_kernels value: {args.use_kernels}")
        print(f"Using kernels: {use_kernels} [device capability: {device_capability}]")
        try:
            from boltzgen.model.kernels import (
                detect_gpu_profile,
                format_gpu_profile,
                gpu_profile_from_specs,
                triton_available,
            )

            if nv_gpus:
                _, gpu_name, gpu_cc, gpu_mib = nv_gpus[0]
                profile = gpu_profile_from_specs(
                    gpu_name,
                    gpu_cc,
                    int(gpu_mib * 1024 * 1024),
                    0,
                    triton_ok=triton_available(),
                )
            else:
                profile = detect_gpu_profile()
            print(format_gpu_profile(profile))
        except Exception:  # noqa: BLE001
            pass

        protocol_config = protocol_configs[protocol]
        print(f"Config overrides for protocol {protocol}: {protocol_config}")

        # Set protocol-specific and user-specified step specific args
        config_args_by_step = parse_config_args(
            protocol_config, args.config, step_names
        )
        protocol_args_by_step = {
            step: list(values) for step, values in protocol_config.items()
        }
        user_config_args_by_step = parse_config_args({}, args.config, step_names)
        enabled_steps = (
            set(args.steps) if getattr(args, "steps", None) is not None else None
        )

        def _step_enabled(step_name: str) -> bool:
            return enabled_steps is None or step_name in enabled_steps

        def _has_checkpoint_override(step_name: str) -> bool:
            return any(
                arg.split("=", 1)[0].strip() == "checkpoint"
                for arg in config_args_by_step.get(step_name, [])
                if "=" in arg
            )

        devices = (
            args.devices if args.devices is not None else max(1, torch.cuda.device_count())
        )
        print(f"Using {devices} devices")

        self.steps = []

        # Design generation
        output_dir = args.output / "intermediate_designs"
        print(f"Raw designs will be saved to: {output_dir}")
        self.adaptive_settings = resolve_adaptive_budget_settings(
            args,
            user_config_args_by_step.get("design", []),
            user_config_args_by_step=user_config_args_by_step,
        )
        if self.adaptive_settings is not None:
            design_target_count = self.adaptive_settings.pilot_designs
            diffusion_batch_size = resolve_adaptive_diffusion_batch_size(
                self.adaptive_settings, args.diffusion_batch_size
            )
            num_batches = math.ceil(design_target_count / diffusion_batch_size)
        else:
            raw_num_designs = getattr(args, "num_designs", None)
            design_target_count = (
                DEFAULT_NUM_DESIGNS if raw_num_designs is None else raw_num_designs
            )
            diffusion_batch_size = args.diffusion_batch_size
            if diffusion_batch_size is None:
                diffusion_batch_size = 1 if design_target_count < 100 else 10
            num_batches = math.ceil(design_target_count / diffusion_batch_size)
        self.design_target_count = design_target_count
        self.diffusion_batch_size = diffusion_batch_size
        self.num_batches = num_batches
        self.sequences_per_backbone = (
            1
            if args.skip_inverse_folding
            else int(getattr(args, "inverse_fold_num_sequences", 1))
        )
        print(f"Using diffusion batch size: {diffusion_batch_size}")
        print(f"Number of diffusion batches: {num_batches}")

        # Configure design checkpoint arguments only when design step is enabled.
        # Skip resolving the default primary checkpoint if overridden via --config,
        # while still preserving secondary multi-checkpoint schedules when requested.
        checkpoint_args = []
        if not args.only_inverse_fold and _step_enabled("design"):
            if not _has_checkpoint_override("design"):
                first_checkpoint_path = get_artifact_path(args, args.design_checkpoints[0])
                checkpoint_args.append(f"checkpoint={first_checkpoint_path}")
            has_schedule_override = any(
                arg.split("=", 1)[0].strip().startswith("override.checkpoints")
                for arg in config_args_by_step.get("design", [])
                if "=" in arg
            )
            if len(args.design_checkpoints) > 1 and not has_schedule_override:
                fraction_per_checkpoint = 1.0 / len(args.design_checkpoints)
                checkpoint_args.append(
                    f"override.checkpoints.first_checkpoint_num_samples={fraction_per_checkpoint}"
                )
                checkpoint_args.append(
                    f"override.checkpoints.checkpoint_list=["
                    + ",".join(
                        f"{{'checkpoint': {{'num_samples': {fraction_per_checkpoint}, 'path': '{get_artifact_path(args, checkpoint)}'}}}}"
                        for checkpoint in args.design_checkpoints[1:]
                    )
                    + "]"
                )
        design_step_and_noise_scale_args = []
        if args.step_scale is not None:
            design_step_and_noise_scale_args.append(
                f"override.diffusion_process_args.step_scale={args.step_scale}"
            )
            # Also disable the schedule when applying a fixed step scale
            design_step_and_noise_scale_args.append(
                f"override.step_scale_schedule=null"
            )
        if args.noise_scale is not None:
            design_step_and_noise_scale_args.append(
                f"override.diffusion_process_args.noise_scale={args.noise_scale}"
            )
            design_step_and_noise_scale_args.append(
                f"override.noise_scale_schedule=null"
            )

        inverse_fold_model_args = []
        exclude_residues = []
        if (args.only_inverse_fold or not args.skip_inverse_folding) and _step_enabled(
            "inverse_folding"
        ):
            inverse_fold_avoid = (
                args.inverse_fold_avoid
                if args.inverse_fold_avoid is not None
                else (
                    "C"
                    if protocol
                    in ["peptide-anything", "nanobody-anything", "antibody-anything"]
                    else ""
                )
            )
            exclude_residues = [
                const.prot_letter_to_token[letter] for letter in inverse_fold_avoid
            ]
            restriction = f"[{', '.join(exclude_residues)}]"
            if use_solublempnn:
                inverse_fold_model_args = (
                    []
                    if _has_checkpoint_override("inverse_folding")
                    else [
                        f"checkpoint={get_artifact_path(args, args.solublempnn_checkpoint)}"
                    ]
                ) + [
                    f"sampling_temperature={args.solublempnn_sampling_temperature}",
                    f"inverse_fold_restriction={restriction}",
                ]
            else:
                inverse_fold_model_args = (
                    []
                    if _has_checkpoint_override("inverse_folding")
                    else [
                        f"checkpoint={get_artifact_path(args, args.inverse_fold_checkpoint)}"
                    ]
                ) + [
                    f"override.use_kernels={use_kernels}",
                    f"override.inverse_fold_args.inverse_fold_restriction={restriction}",
                ]

        if args.only_inverse_fold:
            if exclude_residues:
                print(
                    f"Inverse fold will avoid the following residues: {exclude_residues}"
                )
            print(f"Inverse-folded designs will be saved to: {output_dir}")
            # Designs from inverse folding
            self.steps.append(
                PipelineStep(
                    name="inverse_folding",
                    config_path=args.config_dir
                    / (
                        "inverse_fold_only_solublempnn.yaml"
                        if use_solublempnn
                        else "inverse_fold_only.yaml"
                    ),
                    args=[
                        f"output={output_dir}",
                        f"data.cfg.yaml_path=[{', '.join(str(s) for s in args.design_spec)}]",
                        f"trainer.devices={devices}",
                        f"data.cfg.multiplicity={getattr(args, 'inverse_fold_num_sequences', 10)}",
                        f"data.cfg.moldir={moldir}",
                        f"data.num_workers={args.num_workers}",
                        f"data.cfg.skip_existing={args.reuse}",
                        f"data.cfg.output_dir={output_dir}",
                    ]
                    + inverse_fold_model_args
                    + config_args_by_step.get("inverse_folding", []),
                )
            )
        else:
            # Designs from diffusion model
            self.steps.append(
                PipelineStep(
                    name="design",
                    config_path=args.config_dir / "design.yaml",
                    args=[
                        f"output={output_dir}",
                        f"data.cfg.yaml_path=[{', '.join(str(s) for s in args.design_spec)}]",
                        f"trainer.devices={devices}",
                        f"data.num_workers={args.num_workers}",
                        f"data.cfg.skip_existing={args.reuse}",
                        f"data.cfg.multiplicity={num_batches}",
                        f"diffusion_samples={diffusion_batch_size}",
                        f"override.use_kernels={use_kernels}",
                        f"data.cfg.moldir={moldir}",
                    ]
                    + design_step_and_noise_scale_args
                    + checkpoint_args
                    + config_args_by_step["design"],
                )
            )

            # Inverse folding of diffusion-generated backbones.
            if not args.skip_inverse_folding:
                if len(exclude_residues) > 0:
                    print(
                        f"Inverse fold will avoid the following residues: {exclude_residues}"
                    )

                input_dir = output_dir
                output_dir = args.output / "intermediate_designs_inverse_folded"
                print(f"Inverse-folded designs will be saved to: {output_dir}")
                self.steps.append(
                    PipelineStep(
                        name="inverse_folding",
                        config_path=args.config_dir
                        / (
                            "inverse_fold_solublempnn.yaml"
                            if use_solublempnn
                            else "inverse_fold.yaml"
                        ),
                        args=[
                            f"output={output_dir}",
                            f"data.design_dir={input_dir}",
                            f"data.cfg.multiplicity={args.inverse_fold_num_sequences}",
                            f"data.cfg.num_workers={args.num_workers}",
                            f"data.skip_existing={args.reuse}",
                            f"data.skip_existing_kind=inverse_fold",
                            f"data.cfg.moldir={moldir}",
                            f"trainer.devices={devices}",
                        ]
                        + inverse_fold_model_args
                        + config_args_by_step["inverse_folding"],
                    )
                )

        # Folding
        input_dir = output_dir
        do_design_folding = protocol in ["protein-anything", "protein-small_molecule"]
        need_folding_default_ckpt = (
            _step_enabled("folding") and not _has_checkpoint_override("folding")
        )
        need_design_folding_default_ckpt = (
            do_design_folding
            and _step_enabled("design_folding")
            and not _has_checkpoint_override("design_folding")
        )
        resolved_folding_ckpt = (
            get_artifact_path(args, args.folding_checkpoint)
            if (need_folding_default_ckpt or need_design_folding_default_ckpt)
            else None
        )
        folding_ckpt_args = (
            [f"checkpoint={resolved_folding_ckpt}"]
            if need_folding_default_ckpt
            else []
        )
        design_folding_ckpt_args = (
            [f"checkpoint={resolved_folding_ckpt}"]
            if need_design_folding_default_ckpt
            else []
        )
        self.steps.append(
            PipelineStep(
                name="folding",
                config_path=args.config_dir / "fold.yaml",
                args=[
                    f"output={output_dir}",
                    f"data.design_dir={input_dir}",
                    f"trainer.devices={devices}",
                    f"data.cfg.num_workers={args.num_workers}",
                    f"data.skip_existing={args.reuse}",
                    f"data.skip_existing_kind=folded",
                    f"override.use_kernels={use_kernels}",
                    f"data.cfg.moldir={moldir}",
                ]
                + folding_ckpt_args
                + config_args_by_step["folding"],
            )
        )

        # Design folding
        input_dir = output_dir
        if do_design_folding:
            self.steps.append(
                PipelineStep(
                    name="design_folding",
                    config_path=args.config_dir / "fold.yaml",
                    args=[
                        f"output={output_dir}",
                        f"data.design_dir={input_dir}",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=design_folded",
                        f"override.use_kernels={use_kernels}",
                        f"data.cfg.moldir={moldir}",
                        f"writer.designfolding=True",
                        f"data.cfg.return_designfolding=True",
                    ]
                    + design_folding_ckpt_args
                    + config_args_by_step["design_folding"],
                )
            )

        # Affinity
        use_affinity = protocol in ["protein-small_molecule"]
        if use_affinity:
            affinity_ckpt_args = (
                [f"checkpoint={get_artifact_path(args, args.affinity_checkpoint)}"]
                if _step_enabled("affinity") and not _has_checkpoint_override("affinity")
                else []
            )
            self.steps.append(
                PipelineStep(
                    name="affinity",
                    config_path=args.config_dir / "affinity.yaml",
                    args=[
                        f"output={output_dir}",
                        f"data.design_dir={input_dir}",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=affinity",
                        f"override.use_kernels={use_kernels}",
                        f"data.cfg.moldir={moldir}",
                    ]
                    + affinity_ckpt_args
                    + config_args_by_step["affinity"],
                )
            )

        # Analysis
        if not use_affinity:
            self.steps.append(
                PipelineStep(
                    name="esmfold2_scoring",
                    config_path=args.config_dir / "esmfold2.yaml",
                    args=[
                        f"design_dir={input_dir}",
                        f"data.cfg.moldir={moldir}",
                        f"python={args.esmfold2_python or 'null'}",
                        f"acceleration='{args.esmfold2_acceleration}'",
                        f"devices={devices}",
                        f"reuse={args.reuse}",
                    ]
                    + config_args_by_step["esmfold2_scoring"],
                )
            )

        self.steps.append(
            PipelineStep(
                name="analysis",
                config_path=args.config_dir / "analysis.yaml",
                args=[
                    f"design_dir={input_dir}",
                    f"data.skip_existing={args.reuse and use_affinity}",
                    f"data.skip_existing_kind=analyzed",
                    f"esmfold2_metrics={not use_affinity}",
                    f"data.cfg.moldir={moldir}",
                    f"designfolding_metrics={do_design_folding}",
                    f"delta_sasa_original={args.skip_inverse_folding}",
                    f"noncovalents_original={args.skip_inverse_folding}",
                    f"allatom_fold_metrics={args.skip_inverse_folding}",
                ]
                + config_args_by_step["analysis"],
            )
        )

        # Filtering
        output_dir = args.output / "final_ranked_designs"
        print(f"Final ranked designs will be saved to: {output_dir}")

        # Build filter arguments (precedence: base -> protocol defaults -> explicit CLI flags -> --config)
        filter_base_args = [
            f"design_dir={input_dir}",
            f"outdir={args.output}",
            f"from_inverse_folded={not args.skip_inverse_folding}",
            f"use_affinity={use_affinity}",
            f"filter_designfolding={do_design_folding}",
            f"budget={args.budget}",
        ]

        # Add explicit user CLI filtering overrides
        filter_cli_args = []
        if args.alpha is not None:
            filter_cli_args.append(f"alpha={args.alpha}")
        if args.filter_biased is not None:
            filter_cli_args.append(f"filter_biased={args.filter_biased}")
        if args.refolding_rmsd_threshold is not None:
            filter_cli_args.append(
                f"refolding_rmsd_threshold={args.refolding_rmsd_threshold}"
            )
        if args.metrics_override is not None:
            parsed_metrics = parse_metrics_override(args.metrics_override)
            print(f"Filtering metrics override: {parsed_metrics}")
            filter_cli_args.append(f"metrics_override={json.dumps(parsed_metrics)}")
        if args.additional_filters is not None:
            parsed_filters = parse_additional_filters(args.additional_filters)
            print(f"Filtering additional filters: {parsed_filters}")
            filter_cli_args.append(f"additional_filters={json.dumps(parsed_filters)}")
        if args.size_buckets is not None:
            parsed_size_buckets = parse_size_buckets(args.size_buckets)
            print(f"Filtering size buckets: {parsed_size_buckets}")
            filter_cli_args.append(f"size_buckets={json.dumps(parsed_size_buckets)}")

        filtering_step = PipelineStep(
            name="filtering",
            config_path=args.config_dir / "filtering.yaml",
            args=(
                filter_base_args
                + protocol_args_by_step.get("filtering", [])
                + filter_cli_args
                + user_config_args_by_step["filtering"]
            ),
        )
        self.filtering_step = filtering_step
        self.steps.append(filtering_step)

    def filter_steps(self, enabled_steps: List[str]):
        self.steps = [s for s in self.steps if s.name in enabled_steps]

    def pretty_print(self):
        for i, step in enumerate(self.steps):
            print(f"[{i + 1}] {step.name:25s}")


### Misc utiltiies ###
def check_design_specs(args: argparse.Namespace, moldir: Path, mols: Dict[str, Any]):
    stem_counts = collections.Counter(Path(path).stem for path in args.design_spec)
    duplicates = sorted(stem for stem, count in stem_counts.items() if count > 1)
    if duplicates:
        raise ValueError(
            "Design input filenames must have unique stems; repeated: "
            + ", ".join(duplicates)
        )
    last_banner = ""
    for design_spec in args.design_spec:
        banner = f"************** Checking design spec: {design_spec} **************"
        last_banner = banner
        print(banner)
        check_design_spec(args, moldir, design_spec, mols)
    if last_banner:
        print("*" * len(last_banner))


def check_design_spec(
    args: argparse.Namespace, moldir: Path, design_spec: Path, mols: Dict[str, Any]
):
    """
    Validate a single design specification, color/annotate its structure, and
    write an mmCIF visualization.

    This function parses a YAML design spec with `YamlDesignParser`, applies visual
    annotations to the parsed structure (via B-factors and per-residue color features),
    reports unresolved residues/atoms, and writes a colored mmCIF file if `--output`
    was provided on the CLI.

    - Writes `<output>/<design_spec.stem>.cif` if `args.output` is set.

        * B-factor encodes design/binding (100 for designed, +80 if binding).
        * `design_color_features`: 1.0 for binding residues, 0.8 otherwise.

    Examples
    --------
    From the CLI (via the `check` subcommand):

        $ boltzgen check path/to/design.yaml --output checked/

    From Python:

        moldir = PATH TO MOLDIR
        mols = load_canonicals(moldir=moldir)
        check_design_spec(args, moldir, Path("design.yaml"), mols)
    """
    parser = YamlDesignParser(moldir)
    parsed = parser.parse_yaml(design_spec, mols, moldir)
    structure = parsed.structure
    design_info = parsed.design_info
    design_color_features = np.ones_like(design_info.res_binding_type) * 0.8
    design_color_features[design_info.res_binding_type.astype(bool)] = 1.0
    extract_mask = np.zeros(len(structure.residues), dtype=bool)
    for i, residue in enumerate(structure.residues):
        structure.atoms["bfactor"][
            residue["atom_idx"] : residue["atom_idx"] + residue["atom_num"]
        ] = 100 * design_info.res_design_mask[i] + 80 * design_info.res_binding_type[i]

        atom_positions = structure.atoms["coords"][
            residue["atom_idx"] : residue["atom_idx"] + residue["atom_num"]
        ]
        zero_position_count = ((atom_positions**2).sum(axis=1) < 1e-6).sum()
        if not zero_position_count == len(atom_positions):
            extract_mask[i] = True

    structure_write = structure
    if extract_mask.sum() > 0:
        structure_write = structure.extract_residues(structure, extract_mask)
        design_color_features = design_color_features[extract_mask]

    mmcif = to_mmcif(
        structure_write,
        design_coloring=True,
        color_features=design_color_features,
    )

    # Check for unresolved residues and atoms to log a warning
    unresolved_residues = (~structure.residues["is_present"]).nonzero()[0]
    unresolved_atoms = (~structure.atoms["is_present"]).nonzero()[0]

    print(f"Total designed residues: {design_info.res_design_mask.sum()}")

    if len(unresolved_residues) > 0 or len(unresolved_atoms) > 0:
        atom_to_residue = {}
        for residue_idx, residue in enumerate(structure.residues):
            start = residue["atom_idx"]
            end = start + residue["atom_num"]
            for i in range(start, end):
                atom_to_residue[i] = residue_idx

        residue_to_chain = {}
        residue_in_chain = {}
        for chain in structure.chains:
            start = chain["res_idx"]
            end = start + chain["res_num"]
            j = 1
            for i in range(start, end):
                residue_to_chain[i] = chain["name"]
                residue_in_chain[i] = j
                j += 1

        atom_to_chain = {}
        for chain in structure.chains:
            start = chain["atom_idx"]
            end = start + chain["atom_num"]
            for i in range(start, end):
                atom_to_chain[i] = chain["name"]

        msg = f"There are {len(unresolved_residues)} unresolved residues and {len(unresolved_atoms)} unresolved atoms in the target."
        print(msg)

    if args.output is not None:
        output_path = args.output / (design_spec.stem + ".cif")
    else:
        output_path = design_spec.stem + ".cif"
    with open(output_path, "w") as f:
        f.write(mmcif)
    print(f"Design specification visualization is written to {str(output_path)}")


def get_artifact_path(
    args, artifact: str, repo_type: str = "model", verbose: bool = True
) -> Path:
    """Resolve a local file, Hugging Face artifact, or the upstream SolubleMPNN weights."""
    if artifact == ARTIFACTS["solublempnn"][0]:
        cache = (
            Path(args.cache)
            if args.cache is not None
            else Path(huggingface_hub.constants.HF_HUB_CACHE)
        )
        result = cache / "boltzgen" / "solublempnn_v_48_020.pt"
        if args.force_download or not result.exists():
            result.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                artifact, str(result), hash_prefix=SOLUBLEMPNN_SHA256
            )
    elif artifact.startswith("huggingface:"):
        try:
            _, repo_id, filename = artifact.split(":")
        except ValueError:
            raise ValueError(
                f"Invalid artifact: {artifact}. Expected format: huggingface:<repo_id>:<filename>"
            )
        result = huggingface_hub.hf_hub_download(
            repo_id,
            filename,
            repo_type=repo_type,
            library_name="boltzgen",
            force_download=args.force_download,
            token=args.models_token,
            cache_dir=args.cache,
        )
        result = Path(result)
    else:
        result = Path(artifact)
    if not result.exists():
        raise FileNotFoundError(f"Model not found: {result}")
    if verbose:
        print(f"Using {repo_type} artifact: {result}")
    return result


def parse_config_args(base_config, config_args, valid_step_names):
    config_args_by_step = collections.defaultdict(list)
    config_args_by_step.update(
        {step: list(values) for step, values in base_config.items()}
    )
    if config_args:
        for config in config_args:
            if len(config) < 2:
                raise ValueError(
                    f"Invalid config: {config}. Expected format: <step_name> <arg1>=<value1> <arg2>=<value2> ..."
                )
            step_name = config[0]
            if step_name not in valid_step_names:
                raise ValueError(
                    f"Invalid step name: {step_name}. Available steps: {valid_step_names}"
                )
            key_value_pairs = config[1:]
            config_args_by_step[step_name].extend(key_value_pairs)
    return config_args_by_step


### Filtering argument parsing functions ####
def parse_metrics_override(value_list):
    """Parse metrics_override from key=value pairs."""
    if not value_list:
        return None

    metrics_override = {}
    for item in value_list:
        if "=" in item:
            key, value = item.split("=", 1)
            if value == "" or value.lower() == "none":
                metrics_override[key] = None  # Remove metric
            else:
                try:
                    metrics_override[key] = float(value)
                except ValueError:
                    raise ValueError(
                        f"Invalid weight value for metric '{key}': '{value}'. Must be a number."
                    )
        else:
            raise ValueError(
                f"Invalid metrics_override format: '{item}'. Use 'metric_name=weight' format."
            )
    return metrics_override


def parse_additional_filters(value_list):
    """Parse additional_filters from feature>threshold or feature<threshold format."""
    if not value_list:
        return None

    additional_filters = []
    for item in value_list:
        if ">" in item:
            feature, threshold_str = item.split(">", 1)
            try:
                threshold = float(threshold_str)
                additional_filters.append(
                    {
                        "feature": feature,
                        "threshold": threshold,
                        "lower_is_better": False,  # > means higher is better
                    }
                )
            except ValueError:
                raise ValueError(
                    f"Invalid threshold value: '{threshold_str}'. Must be a number."
                )
        elif "<" in item:
            feature, threshold_str = item.split("<", 1)
            try:
                threshold = float(threshold_str)
                additional_filters.append(
                    {
                        "feature": feature,
                        "threshold": threshold,
                        "lower_is_better": True,  # < means lower is better
                    }
                )
            except ValueError:
                raise ValueError(
                    f"Invalid threshold value: '{threshold_str}'. Must be a number."
                )
        else:
            raise ValueError(
                f"Invalid additional_filters format: '{item}'. Use 'feature>threshold' or 'feature<threshold' format."
            )
    return additional_filters


def parse_size_buckets(value_list):
    """Parse size_buckets from min-max:count format."""
    if not value_list:
        return None

    size_buckets = []
    for item in value_list:
        if ":" in item and "-" in item:
            range_part, count_str = item.split(":", 1)
            if "-" in range_part:
                min_str, max_str = range_part.split("-", 1)
                try:
                    min_size = int(min_str)
                    max_size = int(max_str)
                    count = int(count_str)
                    size_buckets.append(
                        {"num_designs": count, "min": min_size, "max": max_size}
                    )
                except ValueError as e:
                    if "invalid literal" in str(e):
                        raise ValueError(
                            f"Invalid size_buckets format: '{item}'. All values must be integers. Use 'min-max:count' format."
                        )
                    else:
                        raise e
            else:
                raise ValueError(
                    f"Invalid size_buckets format: '{item}'. Use 'min-max:count' format."
                )
        else:
            raise ValueError(
                f"Invalid size_buckets format: '{item}'. Use 'min-max:count' format."
            )
    return size_buckets


def merge_command(args: argparse.Namespace) -> None:
    """
    Merge multiple BoltzGen output directories into a single destination directory so
    the filtering step can be rerun over the combined set of designs.
    """

    def _merge_design_dir(
        sources: list[Path],
        run_tags: dict[Path, str],
        dir_name: str,
        dest_dir: Path,
        id_map: dict[tuple[Path, str], str],
    ) -> int:
        metrics_frames: list[pd.DataFrame] = []
        seq_frames: list[pd.DataFrame] = []
        per_target_frames: list[pd.DataFrame] = []
        molecule_sources: dict[str, Path] = {}
        merged_count = 0

        for root in sources:
            src_dir = root / dir_name
            if not src_dir.exists():
                continue

            run_tag = run_tags[root]
            source_mappings: list[tuple[str, str, str, str]] = []

            metrics_path = src_dir / "aggregate_metrics_analyze.csv"
            if metrics_path.exists():
                df = read_metrics_table(metrics_path)
                if df.empty:
                    message = (
                        f"Metrics file contains no analyzed designs: {metrics_path}. "
                        "Rerun analysis before merging this source."
                    )
                    raise ValueError(message)
                updated_rows = []
                for _, row in df.iterrows():
                    if "id" not in row or "file_name" not in row:
                        raise ValueError(
                            "aggregate_metrics_analyze.csv must contain 'id' and 'file_name' columns."
                        )
                    original_id = str(row["id"])
                    original_file = str(row["file_name"])
                    key = (root, original_id)
                    new_id = id_map.setdefault(key, f"{run_tag}_{original_id}")
                    new_file = _make_new_file_name(original_file, new_id)
                    if pd.notna(row.get("esmfold2_input_hash")):
                        from boltzgen.task.esmfold2.contract import (
                            SCORE_DIR,
                            copy_renamed_result,
                        )

                        row["esmfold2_input_hash"] = copy_renamed_result(
                            src_dir / SCORE_DIR,
                            dest_dir / SCORE_DIR,
                            original_id,
                            new_id,
                            src_dir / original_file,
                        )
                    updated_rows.append(
                        {**row, "id": new_id, "file_name": new_file}
                    )
                    source_mappings.append(
                        (original_id, new_id, original_file, new_file)
                    )
                metrics_frames.append(pd.DataFrame(updated_rows))
                merged_count += len(source_mappings)
            else:
                # Backbones and inverse-folded sequences have different IDs
                # when several sequences are generated per backbone.
                for path in sorted(src_dir.glob("*.cif")):
                    if not path.is_file() or path.stem.endswith("_native"):
                        continue
                    original_id = path.stem
                    new_id = id_map.setdefault(
                        (root, original_id), f"{run_tag}_{original_id}"
                    )
                    original_file = path.name
                    new_file = _make_new_file_name(original_file, new_id)
                    source_mappings.append(
                        (original_id, new_id, original_file, new_file)
                    )

            if not source_mappings:
                continue

            dest_dir.mkdir(parents=True, exist_ok=True)

            for molecule in sorted((src_dir / const.molecules_dirname).glob("*.pkl")):
                destination = dest_dir / const.molecules_dirname / molecule.name
                previous = molecule_sources.get(molecule.name)
                if previous is None and destination.exists():
                    previous = destination
                if previous is not None:
                    previous_bytes = previous.read_bytes()
                    current_bytes = molecule.read_bytes()
                    if previous_bytes != current_bytes:
                        # Repeated SMILES parsing generates different reference
                        # conformers. Preserve all ordered chemistry/properties
                        # while allowing those stochastic coordinates to differ.
                        flags = (
                            Chem.PropertyPickleOptions.AllProps
                            | Chem.PropertyPickleOptions.NoConformers
                        )
                        previous_mol = pickle.loads(previous_bytes)  # noqa: S301
                        current_mol = pickle.loads(current_bytes)  # noqa: S301
                        if previous_mol.ToBinary(flags) != current_mol.ToBinary(flags):
                            message = (
                                f"Conflicting molecule definition for {molecule.stem}: "
                                f"{molecule} and {previous}"
                            )
                            raise ValueError(message)
                    if molecule.name in molecule_sources:
                        continue
                _copy_path(molecule, destination, required=True)
                molecule_sources[molecule.name] = molecule

            seq_path = src_dir / "ca_coords_sequences.pkl.gz"
            if seq_path.exists():
                seq_df = pd.read_pickle(seq_path)
                original_ids = [orig for orig, _, _, _ in source_mappings]
                seq_subset = seq_df[seq_df["id"].astype(str).isin(original_ids)].copy()
                if not seq_subset.empty:
                    id_lookup = {orig: new for orig, new, _, _ in source_mappings}
                    seq_subset["id"] = seq_subset["id"].astype(str).map(id_lookup)
                    seq_frames.append(seq_subset)

            per_target_path = src_dir / "per_target_metrics_analyze.csv"
            if per_target_path.exists():
                per_target_frames.append(read_metrics_table(per_target_path))

            for original_id, new_id, original_file, new_file in source_mappings:
                _copy_design_files(
                    src_dir=src_dir,
                    dest_dir=dest_dir,
                    original_id=original_id,
                    new_id=new_id,
                    original_file=original_file,
                    new_file=new_file,
                    include_refold=True,
                )

        if metrics_frames:
            pd.concat(metrics_frames, ignore_index=True).to_csv(
                dest_dir / "aggregate_metrics_analyze.csv", index=False
            )
        if seq_frames:
            pd.concat(seq_frames, ignore_index=True).to_pickle(
                dest_dir / "ca_coords_sequences.pkl.gz", compression="gzip"
            )
        if per_target_frames:
            pd.concat(per_target_frames, ignore_index=True).to_csv(
                dest_dir / "per_target_metrics_analyze.csv", index=False
            )

        return merged_count

    def _copy_design_files(
        src_dir: Path,
        dest_dir: Path,
        original_id: str,
        new_id: str,
        original_file: str,
        new_file: str,
        include_refold: bool,
    ) -> None:
        source_stem = Path(original_file).stem
        legacy_source = source_stem.endswith("_gen") and not (
            src_dir / f"{source_stem}.npz"
        ).is_file()
        source_prefix = source_stem[:-4] if legacy_source else original_id
        source_metadata_suffix = "_metadata.npz" if legacy_source else ".npz"
        source_metadata = src_dir / f"{source_prefix}{source_metadata_suffix}"
        if legacy_source and source_metadata.is_file() and any(
            source_metadata.with_suffix(suffix).is_file()
            for suffix in (".cif", ".pdb")
        ):
            message = (
                f"Ambiguous legacy metadata for {original_file}: {source_metadata} "
                "also belongs to a separate coordinate file. Restore the matching "
                "metadata before merging."
            )
            raise ValueError(message)
        if new_id.endswith("_gen") and not source_metadata.is_file():
            legacy_metadata = dest_dir / f"{new_id[:-4]}_metadata.npz"
            if legacy_metadata.is_file():
                # Ownership of this old alias is ambiguous; do not let the
                # reader fall back to it for newly copied coordinates.
                message = (
                    f"Cannot merge incomplete design {original_file} over legacy "
                    f"metadata {legacy_metadata}. Restore the source metadata "
                    "or use a fresh output directory."
                )
                raise ValueError(message)
        _copy_path(src_dir / original_file, dest_dir / new_file, required=True)
        # Publish one canonical layout even for legacy inputs, so replacing a
        # design cannot leave a competing metadata/native alias selected later.
        _copy_path(
            source_metadata,
            dest_dir / f"{new_id}.npz",
            required=False,
        )
        _copy_path(
            src_dir / f"{source_prefix}_native.cif",
            dest_dir / f"{new_id}_native.cif",
            required=False,
        )
        _copy_path(
            src_dir / f"{source_prefix}_native.pdb",
            dest_dir / f"{new_id}_native.pdb",
            required=False,
        )
        if include_refold:
            _copy_path(
                src_dir / const.refold_cif_dirname / original_file,
                dest_dir / const.refold_cif_dirname / new_file,
                required=False,
            )
            _copy_path(
                src_dir / const.refold_design_cif_dirname / original_file,
                dest_dir / const.refold_design_cif_dirname / new_file,
                required=False,
            )

    def _make_new_file_name(original_file: str, new_id: str) -> str:
        path = Path(original_file)
        suffix = path.suffix
        return f"{new_id}{suffix}" if suffix else new_id

    def _slugify_run_tag(path: Path, index: int) -> str:
        slug = re.sub(r"[^0-9A-Za-z]+", "-", path.name).strip("-").lower()
        return slug or f"run{index}"

    def _copy_path(src: Path, dst: Path, *, required: bool) -> None:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            # Prediction writers can overwrite coordinates in place. A merged
            # run must not share writable files with its source runs.
            shutil.copy2(src, dst)
        elif required:
            raise FileNotFoundError(f"Required file missing during merge: {src}")
        else:
            # Missing companions in a replacement must not retain old data.
            dst.unlink(missing_ok=True)

    if not args.sources:
        raise ValueError("Provide at least one source directory to merge.")

    dest_root = args.output.expanduser().resolve()

    source_roots: list[Path] = []
    for src in args.sources:
        root = Path(src).expanduser().resolve()
        if root == dest_root:
            print(f"Skipping {root} as it is the destination directory")
            continue
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Source directory not found: {root}")
        if root not in source_roots:
            source_roots.append(root)

    dest_root.mkdir(parents=True, exist_ok=True)

    base_tags = {
        root: _slugify_run_tag(root, idx + 1) for idx, root in enumerate(source_roots)
    }
    run_tags: dict[Path, str] = {}
    used_tags: set[str] = set()
    reserved_tags = set(base_tags.values())
    for root, base_tag in base_tags.items():
        tag = base_tag
        if tag in used_tags:
            # Preserve the names of sources whose base tags are already unique.
            index = 2
            while f"{base_tag}-{index}" in used_tags | reserved_tags:
                index += 1
            tag = f"{base_tag}-{index}"
        run_tags[root] = tag
        used_tags.add(tag)
    id_map: dict[tuple[Path, str], str] = {}

    total_designs = 0
    for dir_name in [
        "intermediate_designs_inverse_folded",
        "intermediate_designs",
    ]:
        dest_dir = dest_root / dir_name
        merged = _merge_design_dir(
            sources=source_roots,
            run_tags=run_tags,
            dir_name=dir_name,
            dest_dir=dest_dir,
            id_map=id_map,
        )
        if merged:
            total_designs += merged
            print(f"- merged {merged} designs into {dest_dir}")

    if total_designs == 0:
        print("No analyzed designs available for filtering.")
    else:
        print("===============================================")
        print(f"Merged {len(source_roots)} source(s) into {dest_root}")
        print(f"Total designs available for filtering: {total_designs}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        run_command(args)
    elif args.command == "configure":
        configure_command(args)
    elif args.command == "execute":
        execute_command(args)
    elif args.command == "download":
        download_command(args)
    elif args.command == "check":
        check_command(args)
    elif args.command == "merge":
        merge_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
