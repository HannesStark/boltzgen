from boltzgen.utils.quiet import quiet_startup

quiet_startup()

from collections.abc import Iterable
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path

# Disable Triton auto-tuning during inference
os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

from typing import List, Optional, Union

import torch
from omegaconf import OmegaConf, listconfig
from pytorch_lightning import LightningModule, Trainer

from pytorch_lightning.strategies import DDPStrategy
from lightning_fabric.plugins.environments import (
    ClusterEnvironment,
    LightningEnvironment,
    TorchElasticEnvironment,
)

from boltzgen.task.predict.data_from_generated import FromGeneratedDataModule
from boltzgen.task.predict.writer import (
    DesignWriter,
    FoldingWriter,
)
from boltzgen.task.task import Task
from boltzgen.utils.pipeline_progress_bar import PipelineProgressBar
from boltzgen.model.models.boltz import Boltz


_ACTIVE_MODEL_CACHE: Optional[dict] = None


def predict_model_cache_key(
    checkpoint: str,
    use_ema: bool,
    checkpoint_diffusion_conditioning: bool,
    compile_pairformer: bool,
    compile_structure: bool,
    override: Optional[dict],
    trainer_precision: Optional[object] = None,
    trainer_accelerator: Optional[object] = None,
) -> tuple:
    """Return a hashable cache key for reusing a loaded Boltz model across steps."""
    override_plain = (
        OmegaConf.to_container(override, resolve=True)
        if OmegaConf.is_config(override)
        else (override or {})
    )
    ckpt_identity: object = str(checkpoint)
    ckpt_path = Path(checkpoint)
    try:
        st = ckpt_path.stat()
        ckpt_identity = (
            str(ckpt_path.resolve()),
            st.st_dev,
            st.st_ino,
            st.st_size,
            st.st_mtime_ns,
        )
    except OSError:
        pass
    return (
        ckpt_identity,
        bool(use_ema),
        bool(checkpoint_diffusion_conditioning),
        bool(compile_pairformer),
        bool(compile_structure),
        str(trainer_precision),
        str(trainer_accelerator),
        json.dumps(override_plain, sort_keys=True, default=str),
    )


@contextmanager
def predict_model_cache():
    """Enable bounded cross-step Boltz model reuse for an in-process pipeline."""
    global _ACTIVE_MODEL_CACHE
    prev = _ACTIVE_MODEL_CACHE
    cache: dict = {"models": {}, "retain_keys": set()}
    _ACTIVE_MODEL_CACHE = cache
    try:
        yield cache
    finally:
        cache["models"].clear()
        cache["retain_keys"].clear()
        _ACTIVE_MODEL_CACHE = prev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def release_unused_cached_models(retain_keys: set) -> None:
    """Drop any cached models not needed by remaining pipeline steps."""
    if _ACTIVE_MODEL_CACHE is None:
        return
    _ACTIVE_MODEL_CACHE["retain_keys"] = set(retain_keys)
    models = _ACTIVE_MODEL_CACHE["models"]
    dropped = False
    for key in list(models.keys()):
        if key not in retain_keys:
            del models[key]
            dropped = True
    if dropped:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def parse_slurm_ntasks_per_node() -> Union[int, str]:
    """Parse SLURM_NTASKS_PER_NODE (including formats like '4(x2)' or '4,2')."""
    raw_ntasks = os.environ.get("SLURM_NTASKS_PER_NODE")
    if not raw_ntasks:
        return "auto"
    token = raw_ntasks.split("(", 1)[0].split(",", 1)[0].strip()
    if not token:
        return "auto"
    return int(token)


def build_predict_trainer(
    trainer_cfg: dict,
    *,
    output: str,
    callbacks: list,
    num_samples: int,
    slurm: bool = False,
) -> Trainer:
    """Configure and validate a Lightning Trainer for single- or multi-GPU prediction."""
    trainer_args = dict(trainer_cfg)
    if slurm:
        trainer_args["devices"] = parse_slurm_ntasks_per_node()
        trainer_args["num_nodes"] = int(os.environ.get("SLURM_NNODES", 1))

    devices = trainer_args.get("devices", 1)
    is_device_seq = isinstance(devices, (list, tuple, listconfig.ListConfig))
    num_devices = len(devices) if is_device_seq else devices
    if isinstance(num_devices, int) and num_devices > 1 and num_devices > num_samples:
        count = max(1, num_samples)
        devices = list(devices)[:count] if is_device_seq else count
        msg = f"Fewer designs than devices. Setting devices to {devices}."
        print(msg)
        trainer_args["devices"] = devices
        num_devices = count
    elif is_device_seq and isinstance(devices, tuple):
        trainer_args["devices"] = list(devices)

    num_nodes = trainer_args.get("num_nodes", 1)
    default_strategy = (
        DDPStrategy()
        if (isinstance(num_devices, int) and num_devices > 1)
        or (isinstance(num_nodes, int) and num_nodes > 1)
        else "auto"
    )
    trainer_args.setdefault("strategy", default_strategy)

    if (
        not slurm
        and os.environ.get("SLURM_NTASKS") == "1"
        and trainer_args.get("num_nodes", 1) == 1
        and not TorchElasticEnvironment.detect()
    ):
        # One SLURM task reserves GPUs but does not launch DDP workers.
        # Materialize iterables once so checking cannot consume a generator.
        plugins = trainer_args.get("plugins")
        if plugins is None:
            plugins = []
        elif isinstance(plugins, Iterable):
            plugins = list(plugins)
        else:
            plugins = [plugins]
        if not any(isinstance(plugin, ClusterEnvironment) for plugin in plugins):
            plugins.append(LightningEnvironment())
        trainer_args["plugins"] = plugins

    trainer = Trainer(
        default_root_dir=output,
        callbacks=callbacks,
        **trainer_args,
    )
    expected_ranks = trainer.num_devices * trainer.num_nodes
    if trainer.world_size != expected_ranks:
        raise ValueError(
            "Prediction launcher and device counts disagree: "
            f"{trainer.world_size} launcher ranks for "
            f"{expected_ranks} configured workers. Check the launcher, "
            "devices and num_nodes settings."
        )
    if expected_ranks > num_samples:
        raise ValueError(
            f"Prediction has {num_samples} records but "
            f"{expected_ranks} workers. Set fewer devices or num_nodes so "
            "each worker receives at least one record."
        )
    return trainer


class Predict(Task):
    """A task to run model inference."""

    def __init__(
        self,
        data: Union[FromGeneratedDataModule],
        writer: Union[DesignWriter, FoldingWriter],
        checkpoint: str,
        output: str,
        name: str,
        recycling_steps: int,
        sampling_steps: int,
        diffusion_samples: int = 1,
        keys_dict_out: Optional[List] = None,
        keys_dict_batch: Optional[List] = None,
        slurm: bool = False,
        matmul_precision: Optional[str] = None,
        trainer: Optional[dict] = None,
        override: Optional[dict] = None,
        debug: bool = False,
        use_ema: bool = False,
        write_manifest: bool = False,
        compile_pairformer: bool = False,
        compile_structure: bool = False,
        checkpoint_diffusion_conditioning: bool = False,
    ) -> None:
        """Initialize the task.

        Parameters
        ----------
        checkpoint : str
            The path to the model checkpoint.
        output : str
            The path to save the inference results.
        slurm : bool, optional
            Whether to run on SLURM, by default False
        matmul_precision : Optional[str], optional
            The matmul precision, by default None
        trainer : Optional[dict], optional
            The configuration for the trainer, by default None
        override : Optional[dict], optional
            The override configuration for the model, by default None

        """
        self.data = data
        self.checkpoint = checkpoint
        self.output = output
        self.slurm = slurm
        self.matmul_precision = matmul_precision
        self.trainer = trainer
        self.override = override if override is not None else {}
        self.predict_args = {
            "recycling_steps": recycling_steps,
            "sampling_steps": sampling_steps,
            "diffusion_samples": diffusion_samples,
            "save_traj": bool(
                getattr(writer, "save_traj", False)
                or getattr(writer, "save_x0_traj", False)
                or (
                    keys_dict_out is not None
                    and (
                        "coords_traj" in keys_dict_out
                        or "x0_coords_traj" in keys_dict_out
                    )
                )
            ),
        }
        if keys_dict_batch is not None:
            self.predict_args["keys_dict_batch"] = keys_dict_batch
        if keys_dict_out is not None:
            self.predict_args["keys_dict_out"] = keys_dict_out
        self.debug = debug
        self.use_ema = use_ema
        self.write_manifest = write_manifest
        self.writer = writer
        self.compile_pairformer = compile_pairformer
        self.compile_structure = compile_structure
        self.checkpoint_diffusion_conditioning = checkpoint_diffusion_conditioning

    def run(self, config: OmegaConf = None, run_prediction=True) -> None:  # noqa: ARG002
        # Silence warnings and pytorch lightning tips
        quiet_startup()

        # Exit quickly if no predictions are needed
        if len(self.data.predict_set) == 0:
            print("No predictions required")
            return

        # Set no grad (restored in finally for safe in-process multi-step runs)
        prev_grad = torch.is_grad_enabled()
        prev_matmul_precision = torch.get_float32_matmul_precision()
        torch.set_grad_enabled(False)
        try:
            # Experiment with this during training (high or medium)
            if self.matmul_precision is not None:
                torch.set_float32_matmul_precision(self.matmul_precision)

            # Create trainer dict
            if self.trainer is None:
                self.trainer = {}

            # Flip some arguments in debug mode
            devices = self.trainer.get("devices", 1)

            if self.debug:
                if isinstance(devices, int):
                    devices = 1
                elif isinstance(devices, (list, tuple, listconfig.ListConfig)):
                    devices = [devices[0]]
                self.trainer["devices"] = devices
                self.data.num_workers = 0

            # slurm
            if self.slurm:
                self.trainer["devices"] = parse_slurm_ntasks_per_node()
                self.trainer["num_nodes"] = int(os.environ.get("SLURM_NNODES", 1))
                devices = self.trainer["devices"]

            # Set up device count early to know if model caching applies
            num_devices = (
                len(devices)
                if isinstance(devices, (list, tuple, listconfig.ListConfig))
                else devices
            )
            single_device = (
                not self.slurm
                and self.trainer.get("num_nodes", 1) == 1
                and num_devices == 1
            )
            cache_key = None
            reused_model = None
            if single_device and _ACTIVE_MODEL_CACHE is not None:
                cache_key = predict_model_cache_key(
                    self.checkpoint,
                    self.use_ema,
                    self.checkpoint_diffusion_conditioning,
                    self.compile_pairformer,
                    self.compile_structure,
                    self.override,
                    trainer_precision=self.trainer.get("precision"),
                    trainer_accelerator=self.trainer.get("accelerator"),
                )
                reused_model = _ACTIVE_MODEL_CACHE["models"].pop(cache_key, None)

            if reused_model is not None:
                self.model_module = reused_model
                self.model_module._trainer = None
                self.model_module.predict_args = self.predict_args
                self.model_module.inference_counter = 0
                if hasattr(self.model_module, "_invalidate_inference_caches"):
                    self.model_module._invalidate_inference_caches()
                self.model_module.eval()
            else:
                # Load model
                self.model_module: LightningModule = Boltz.load_from_checkpoint(
                    self.checkpoint,
                    strict=True,
                    use_ema=self.use_ema,
                    checkpoint_diffusion_conditioning=self.checkpoint_diffusion_conditioning,
                    map_location="cpu",
                    weights_only=False,
                    predict_args=self.predict_args,
                    **self.override,
                )
                self.model_module.eval()

                if self.compile_pairformer:
                    self.model_module.is_pairformer_compiled = True
                    self.model_module.pairformer_module = torch.compile(
                        self.model_module.pairformer_module,
                        dynamic=True,
                        fullgraph=False,
                    )
                if self.compile_structure:
                    self.model_module.structure_module.score_model.is_token_transformer_compiled = True
                    self.model_module.structure_module.score_model.token_transformer = (
                        torch.compile(
                            self.model_module.structure_module.score_model.token_transformer,
                            dynamic=True,
                            fullgraph=False,
                        )
                    )

            callbacks = [self.writer] + (
                [PipelineProgressBar()]
                if os.environ.get("BOLTZGEN_PIPELINE_STEP")
                else []
            )
            self.lightning_trainer = build_predict_trainer(
                self.trainer,
                output=self.output,
                callbacks=callbacks,
                num_samples=len(self.data.predict_set),
                slurm=self.slurm,
            )
            if run_prediction:
                # Run prediction
                self.lightning_trainer.predict(
                    self.model_module, datamodule=self.data, return_predictions=False
                )
                self.lightning_trainer.strategy.barrier("prediction writes complete")
                if (
                    cache_key is not None
                    and _ACTIVE_MODEL_CACHE is not None
                    and cache_key in _ACTIVE_MODEL_CACHE["retain_keys"]
                    and not getattr(self.model_module, "checkpoints", None)
                ):
                    self.model_module._trainer = None
                    if hasattr(self.model_module, "_invalidate_inference_caches"):
                        self.model_module._invalidate_inference_caches()
                    _ACTIVE_MODEL_CACHE["models"][cache_key] = self.model_module
                del self.model_module
        finally:
            torch.set_grad_enabled(prev_grad)
            if self.matmul_precision is not None:
                torch.set_float32_matmul_precision(prev_matmul_precision)
