"""Shared training runner for per-dimension trajectory diffusion."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import torch
from diffusers import StableAudioDiTModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader

from src.diffusion.scheduler_factory import create_training_scheduler, normalize_training_mode
from src.diffusion.text_encoder import build_text_encoder, encode_prompts
from src.diffusion.training import run_training_step
from src.diffusion.trajectory_model import build_trajectory_transformer
from src.runtime_configs import DimensionTrainingConfig, TrainingPaths, TrainingRuntime
from src.utils.device import move_optimizer_to_device, resolve_device
from src.utils.normalization import TrajectoryNormalizer

logger = logging.getLogger(__name__)


def run_dimension_training(
    *,
    spec,
    json_dir: str,
    dimension_csv: str,
    data_dir: str,
    model_dir: str,
    checkpoint: str | None = None,
    batch_size: int = 32,
    epochs: int = 100,
    learning_rate: float = 3e-4,
    training_mode: str = "ddpm",
    text_encoder_name_or_path: str = "BAAI/bge-base-zh-v1.5",
    cfg_scale: float = 3.0,
    cfg_dropout: float = 0.1,
    use_cfg: bool = True,
    smoothness_lambda: float = 0.0,
    lr_scheduler_name: str = "cosine",
    lr_warmup_steps: int = 500,
    max_grad_norm: float = 1.0,
    min_snr_gamma: float | None = 5.0,
    gradient_checkpointing: bool = False,
    use_ema: bool = False,
    ema_decay: float = 0.9999,
    resume: bool = False,
    device: str = "cuda",
):
    """Train a single trajectory dimension with diffusers-native components."""

    config = _build_training_config(
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_dir=data_dir,
        model_dir=model_dir,
        checkpoint=checkpoint,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        training_mode=training_mode,
        text_encoder_name_or_path=text_encoder_name_or_path,
        cfg_scale=cfg_scale,
        cfg_dropout=cfg_dropout,
        use_cfg=use_cfg,
        smoothness_lambda=smoothness_lambda,
        lr_scheduler_name=lr_scheduler_name,
        lr_warmup_steps=lr_warmup_steps,
        max_grad_norm=max_grad_norm,
        min_snr_gamma=min_snr_gamma,
        gradient_checkpointing=gradient_checkpointing,
        use_ema=use_ema,
        ema_decay=ema_decay,
        resume=resume,
        device=device,
    )
    device_obj = resolve_device(config.device)
    paths = _build_training_paths(config)
    _validate_training_args(
        spec=spec,
        batch_size=config.batch_size,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        cfg_scale=config.cfg_scale,
        cfg_dropout=config.cfg_dropout,
        lr_warmup_steps=config.lr_warmup_steps,
        max_grad_norm=config.max_grad_norm,
        min_snr_gamma=config.min_snr_gamma,
        ema_decay=config.ema_decay,
    )

    dataloader, normalizer = _prepare_training_data(
        spec=spec,
        json_dir=config.json_dir,
        dimension_csv=config.dimension_csv,
        data_dir=paths.data_dir,
        batch_size=config.batch_size,
    )
    runtime = _build_training_runtime(
        spec=spec,
        config=config,
        device=device_obj,
        num_training_steps=max(1, config.epochs * len(dataloader)),
    )

    start_epoch = 0
    global_step = 0
    load_path = _resolve_load_path(
        checkpoint=config.checkpoint,
        resume=config.resume,
        checkpoint_dir=paths.checkpoint_dir,
    )
    if load_path is not None:
        loaded = _load_training_bundle(
            load_path=load_path,
            model=runtime.model,
            training_mode=config.training_mode,
            device=device_obj,
            optimizer=runtime.optimizer if config.resume else None,
            lr_scheduler=runtime.lr_scheduler if config.resume else None,
            ema_model=runtime.ema_model if config.resume else None,
        )
        start_epoch = loaded["epoch"] if config.resume else 0
        global_step = loaded["global_step"] if config.resume else 0

    training_config, model_metadata = _build_training_records(
        spec=spec,
        config=config,
        scheduler=runtime.scheduler,
    )
    _log_training_start(
        spec=spec,
        config=config,
        device=device_obj,
        sample_count=len(dataloader.dataset),
        training_config=training_config,
    )

    runtime.model.train()
    for epoch in range(start_epoch, config.epochs):
        avg_loss, global_step = _run_training_epoch(
            spec=spec,
            config=config,
            dataloader=dataloader,
            normalizer=normalizer,
            runtime=runtime,
            device=device_obj,
            global_step=global_step,
        )
        current_lr = runtime.optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch %s/%s | loss=%.6f | lr=%.8f | step=%s",
            epoch + 1,
            config.epochs,
            avg_loss,
            current_lr,
            global_step,
        )
        _save_training_bundle(
            save_dir=paths.checkpoint_dir,
            runtime=runtime,
            model_metadata=model_metadata,
            training_config=training_config,
            epoch=epoch + 1,
            global_step=global_step,
            use_ema_for_export=False,
        )

    _save_training_bundle(
        save_dir=paths.final_dir,
        runtime=runtime,
        model_metadata=model_metadata,
        training_config=training_config,
        epoch=config.epochs,
        global_step=global_step,
        use_ema_for_export=True,
    )

    return {
        "final_model_dir": str(paths.final_dir),
        "checkpoint_dir": str(paths.checkpoint_dir),
        "training_mode": config.training_mode,
        "global_step": global_step,
    }


def _build_training_config(
    *,
    json_dir: str,
    dimension_csv: str,
    data_dir: str,
    model_dir: str,
    checkpoint: str | None,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    training_mode: str,
    text_encoder_name_or_path: str,
    cfg_scale: float,
    cfg_dropout: float,
    use_cfg: bool,
    smoothness_lambda: float,
    lr_scheduler_name: str,
    lr_warmup_steps: int,
    max_grad_norm: float,
    min_snr_gamma: float | None,
    gradient_checkpointing: bool,
    use_ema: bool,
    ema_decay: float,
    resume: bool,
    device: str,
) -> DimensionTrainingConfig:
    return DimensionTrainingConfig(
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_dir=data_dir,
        model_dir=model_dir,
        checkpoint=checkpoint,
        batch_size=int(batch_size),
        epochs=int(epochs),
        learning_rate=float(learning_rate),
        training_mode=normalize_training_mode(training_mode),
        text_encoder_name_or_path=text_encoder_name_or_path,
        cfg_scale=float(cfg_scale),
        cfg_dropout=float(cfg_dropout),
        use_cfg=bool(use_cfg),
        smoothness_lambda=float(smoothness_lambda),
        lr_scheduler_name=str(lr_scheduler_name),
        lr_warmup_steps=int(lr_warmup_steps),
        max_grad_norm=float(max_grad_norm),
        min_snr_gamma=None if min_snr_gamma is None else float(min_snr_gamma),
        gradient_checkpointing=bool(gradient_checkpointing),
        use_ema=bool(use_ema),
        ema_decay=float(ema_decay),
        resume=bool(resume),
        device=device,
    )


def _build_training_paths(config: DimensionTrainingConfig) -> TrainingPaths:
    final_dir = Path(config.model_dir)
    return TrainingPaths(
        final_dir=final_dir,
        checkpoint_dir=final_dir / "checkpoint-last",
        data_dir=Path(config.data_dir),
    )


def _prepare_training_data(*, spec, json_dir: str, dimension_csv: str, data_dir: Path, batch_size: int):
    _ensure_preprocessed_data(
        spec=spec,
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_dir=data_dir,
    )
    dataset = spec.dataset_cls(json_dir=json_dir, dimension_csv=dimension_csv, save_dir=str(data_dir))
    dataset.load_data()
    if len(dataset) == 0:
        raise ValueError(f"No training samples found for dimension '{spec.name}'.")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=dataset.diffusion_collate,
    )
    normalizer = TrajectoryNormalizer(str(data_dir))
    normalizer.load_stats()
    return dataloader, normalizer


def _build_training_runtime(
    *,
    spec,
    config: DimensionTrainingConfig,
    device: torch.device,
    num_training_steps: int,
) -> TrainingRuntime:
    tokenizer, text_encoder, hidden_size = build_text_encoder(
        config.text_encoder_name_or_path,
        device=device,
    )
    model = build_trajectory_transformer(
        channels=spec.channels,
        text_hidden_size=hidden_size,
    ).to(device)
    if config.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    scheduler = create_training_scheduler(config.training_mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    ema_model = _build_ema_model(model, config, device=device) if config.use_ema else None
    lr_scheduler = get_scheduler(
        config.lr_scheduler_name,
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=num_training_steps,
    )
    return TrainingRuntime(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        model=model,
        scheduler=scheduler,
        optimizer=optimizer,
        ema_model=ema_model,
        lr_scheduler=lr_scheduler,
    )


def _build_training_records(*, spec, config: DimensionTrainingConfig, scheduler) -> tuple[dict, dict]:
    cfg_dropout_prob = float(config.cfg_dropout if config.use_cfg else 0.0)
    training_config = {
        "dimension": spec.name,
        "training_mode": config.training_mode,
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "cfg_scale": config.cfg_scale,
        "cfg_dropout_prob": cfg_dropout_prob,
        "smoothness_lambda": config.smoothness_lambda,
        "lr_scheduler_name": config.lr_scheduler_name,
        "lr_warmup_steps": config.lr_warmup_steps,
        "max_grad_norm": config.max_grad_norm,
        "min_snr_gamma": config.min_snr_gamma,
        "gradient_checkpointing": config.gradient_checkpointing,
        "use_ema": config.use_ema,
        "ema_decay": config.ema_decay,
        "text_encoder_name_or_path": config.text_encoder_name_or_path,
    }
    model_metadata = {
        "dimension": spec.name,
        "training_mode": config.training_mode,
        "traj_channels": spec.channels,
        "sample_size": 60,
        "text_encoder_name_or_path": config.text_encoder_name_or_path,
        "normalization_method": "mean_std",
        "cfg_dropout_prob": cfg_dropout_prob,
        "ema_enabled": config.use_ema,
        "ema_decay": config.ema_decay,
        "min_snr_gamma": config.min_snr_gamma,
    }
    extra = _build_mode_specific_records(config=config, scheduler=scheduler)
    training_config.update(extra)
    model_metadata.update(extra)
    return training_config, model_metadata


def _build_mode_specific_records(*, config: DimensionTrainingConfig, scheduler) -> dict:
    if config.training_mode == "ddpm":
        return {
            "ddpm_prediction_type": scheduler.config.prediction_type,
            "ddpm_beta_schedule": scheduler.config.beta_schedule,
            "ddpm_num_train_timesteps": int(scheduler.config.num_train_timesteps),
            "ddpm_loss_weighting": "min_snr" if config.min_snr_gamma is not None else "uniform",
        }
    if config.training_mode == "flowmatch":
        return {
            "flow_matching_path": "linear_gaussian",
            "flow_matching_target": "velocity",
            "flow_matching_time_sampling": "continuous_uniform",
            "flow_matching_scheduler": scheduler.__class__.__name__,
            "flow_matching_scheduler_shift": float(getattr(scheduler.config, "shift", 1.0)),
        }
    return {}


def _log_training_start(*, spec, config: DimensionTrainingConfig, device: torch.device, sample_count: int, training_config: dict) -> None:
    logger.info("Training %s trajectories on %s", spec.name, device)
    logger.info("Samples: %s | Batch size: %s", sample_count, config.batch_size)
    logger.info("Smoothness lambda reserved but disabled in v1: %s", config.smoothness_lambda)
    if config.training_mode == "ddpm":
        logger.info(
            "DDPM | prediction=%s | beta_schedule=%s | min_snr_gamma=%s",
            training_config["ddpm_prediction_type"],
            training_config["ddpm_beta_schedule"],
            config.min_snr_gamma,
        )
    if config.training_mode == "flowmatch":
        logger.info(
            "Flow Matching | path=%s | target=%s | shift=%.4f",
            training_config["flow_matching_path"],
            training_config["flow_matching_target"],
            training_config["flow_matching_scheduler_shift"],
        )


def _run_training_epoch(
    *,
    spec,
    config: DimensionTrainingConfig,
    dataloader,
    normalizer,
    runtime: TrainingRuntime,
    device: torch.device,
    global_step: int,
) -> tuple[float, int]:
    epoch_loss = 0.0
    num_batches = 0
    for batch in dataloader:
        loss = _run_training_batch(
            spec=spec,
            config=config,
            batch=batch,
            normalizer=normalizer,
            runtime=runtime,
            device=device,
        )
        epoch_loss += float(loss.item())
        num_batches += 1
        global_step += 1
    return epoch_loss / max(1, num_batches), global_step


def _run_training_batch(
    *,
    spec,
    config: DimensionTrainingConfig,
    batch,
    normalizer,
    runtime: TrainingRuntime,
    device: torch.device,
):
    batch_traj = batch["past_traj"]
    _validate_batch_tensor(batch_traj, expected_channels=spec.channels)
    clean = normalizer.normalize_mean_std(batch_traj).permute(0, 2, 1).contiguous().to(device)
    prompts = _drop_prompts(
        batch["prompts"],
        dropout_prob=float(config.cfg_dropout if config.use_cfg else 0.0),
    )
    text_features = encode_prompts(
        prompts=prompts,
        tokenizer=runtime.tokenizer,
        text_encoder=runtime.text_encoder,
        device=device,
    )
    loss = run_training_step(
        training_mode=config.training_mode,
        model=runtime.model,
        scheduler=runtime.scheduler,
        clean=clean,
        text_features=text_features,
        min_snr_gamma=config.min_snr_gamma,
    )
    runtime.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(runtime.model.parameters(), config.max_grad_norm)
    runtime.optimizer.step()
    runtime.lr_scheduler.step()
    if runtime.ema_model is not None:
        runtime.ema_model.step(runtime.model.parameters())
    return loss


def _ensure_preprocessed_data(*, spec, json_dir: str, dimension_csv: str, data_dir: Path) -> None:
    traj_path = data_dir / spec.traj_filename
    prompts_path = data_dir / spec.prompts_filename
    stats_paths = tuple(data_dir / name for name in ("mean.pt", "std.pt", "max.pt", "min.pt"))
    if traj_path.exists() and prompts_path.exists() and all(path.exists() for path in stats_paths):
        return

    dataset = spec.dataset_cls(json_dir=json_dir, dimension_csv=dimension_csv, save_dir=str(data_dir))
    dataset.preprocess_file2data()
    if (
        not traj_path.exists()
        or not prompts_path.exists()
        or not all(path.exists() for path in stats_paths)
    ):
        raise FileNotFoundError(
            f"Preprocessed files for '{spec.name}' were not fully created under {data_dir}."
        )


def _resolve_load_path(*, checkpoint: str | None, resume: bool, checkpoint_dir: Path) -> Path | None:
    if checkpoint:
        return Path(checkpoint)
    if resume and checkpoint_dir.exists():
        return checkpoint_dir
    return None


def _validate_training_args(
    *,
    spec,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    cfg_scale: float,
    cfg_dropout: float,
    lr_warmup_steps: int,
    max_grad_norm: float,
    min_snr_gamma: float | None,
    ema_decay: float,
) -> None:
    if spec.channels <= 0:
        raise ValueError(f"Dimension '{spec.name}' must define a positive channel count.")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if int(epochs) <= 0:
        raise ValueError("epochs must be a positive integer.")
    if float(learning_rate) <= 0.0:
        raise ValueError("learning_rate must be positive.")
    if float(cfg_scale) < 0.0:
        raise ValueError("cfg_scale must be non-negative.")
    if not 0.0 <= float(cfg_dropout) <= 1.0:
        raise ValueError("cfg_dropout must be in [0.0, 1.0].")
    if int(lr_warmup_steps) < 0:
        raise ValueError("lr_warmup_steps must be non-negative.")
    if float(max_grad_norm) <= 0.0:
        raise ValueError("max_grad_norm must be positive.")
    if min_snr_gamma is not None and float(min_snr_gamma) <= 0.0:
        raise ValueError("min_snr_gamma must be positive when provided.")
    if not 0.0 < float(ema_decay) < 1.0:
        raise ValueError("ema_decay must be in (0.0, 1.0).")


def _validate_batch_tensor(batch_traj: torch.Tensor, *, expected_channels: int) -> None:
    if batch_traj.ndim != 3:
        raise ValueError(
            f"Expected batch trajectory tensor with shape (B, T, C), got ndim={batch_traj.ndim}."
        )
    if batch_traj.shape[1] != 60:
        raise ValueError(f"Expected trajectory length 60, got {batch_traj.shape[1]}.")
    if batch_traj.shape[2] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} channels, got {batch_traj.shape[2]}."
        )


def _drop_prompts(prompts, *, dropout_prob: float) -> list[str]:
    if dropout_prob <= 0.0:
        return [str(prompt) for prompt in prompts]
    random_mask = torch.rand(len(prompts))
    return [
        "" if random_mask[idx].item() < dropout_prob else str(prompt)
        for idx, prompt in enumerate(prompts)
    ]


def _save_training_bundle(
    *,
    save_dir: Path,
    runtime: TrainingRuntime,
    model_metadata: dict,
    training_config: dict,
    epoch: int,
    global_step: int,
    use_ema_for_export: bool,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    transformer_dir = save_dir / "transformer"
    _replace_pretrained_dir(transformer_dir, runtime.model)
    if runtime.ema_model is not None:
        ema_dir = save_dir / "transformer_ema"
        _replace_pretrained_dir(ema_dir, runtime.ema_model)
        if use_ema_for_export:
            _replace_pretrained_dir(transformer_dir, runtime.ema_model)
    _replace_pretrained_dir(save_dir / "scheduler", runtime.scheduler)
    _write_json(save_dir / "model_metadata.json", model_metadata)
    _write_json(save_dir / "training_config.json", training_config)
    state = {
        "epoch": int(epoch),
        "global_step": int(global_step),
    }
    if not use_ema_for_export:
        state["optimizer_state_dict"] = runtime.optimizer.state_dict()
        state["lr_scheduler_state_dict"] = runtime.lr_scheduler.state_dict()
    torch.save(state, save_dir / "training_state.pt")


def _load_training_bundle(
    *,
    load_path: Path,
    model,
    training_mode: str,
    device: torch.device,
    optimizer=None,
    lr_scheduler=None,
    ema_model=None,
) -> dict:
    if not (load_path / "transformer").exists():
        raise FileNotFoundError(f"Checkpoint transformer directory not found: {load_path / 'transformer'}")

    metadata_path = load_path / "model_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        saved_mode = normalize_training_mode(metadata["training_mode"])
        if saved_mode != normalize_training_mode(training_mode):
            raise ValueError(
                f"Checkpoint training_mode '{saved_mode}' does not match requested '{training_mode}'."
            )

    loaded_model = StableAudioDiTModel.from_pretrained(load_path / "transformer").to(device)
    model.load_state_dict(loaded_model.state_dict())
    ema_dir = load_path / "transformer_ema"
    if ema_model is not None and ema_dir.exists():
        loaded_ema = EMAModel.from_pretrained(ema_dir, model_cls=StableAudioDiTModel)
        loaded_ema.to(device=device)
        ema_model.load_state_dict(loaded_ema.state_dict())

    state_path = load_path / "training_state.pt"
    if not state_path.exists():
        return {"epoch": 0, "global_step": 0}

    state = torch.load(state_path, map_location=device)
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        move_optimizer_to_device(optimizer, device)
    if lr_scheduler is not None and "lr_scheduler_state_dict" in state:
        lr_scheduler.load_state_dict(state["lr_scheduler_state_dict"])
    return {
        "epoch": int(state.get("epoch", 0)),
        "global_step": int(state.get("global_step", 0)),
    }


def _build_ema_model(model, config: DimensionTrainingConfig, *, device: torch.device) -> EMAModel:
    ema_model = EMAModel(
        model.parameters(),
        decay=config.ema_decay,
        model_cls=StableAudioDiTModel,
        model_config=model.config,
    )
    ema_model.to(device=device)
    return ema_model


def _replace_pretrained_dir(save_dir: Path, component) -> None:
    if save_dir.exists():
        shutil.rmtree(save_dir)
    component.save_pretrained(save_dir)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
