"""Shared runtime dataclasses used by training and inference orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DimensionTrainingConfig:
    json_dir: str
    dimension_csv: str
    data_dir: str
    model_dir: str
    checkpoint: str | None = None
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 3e-4
    training_mode: str = "ddpm"
    text_encoder_name_or_path: str = "BAAI/bge-base-zh-v1.5"
    cfg_scale: float = 3.0
    cfg_dropout: float = 0.1
    use_cfg: bool = True
    smoothness_lambda: float = 0.0
    lr_scheduler_name: str = "cosine"
    lr_warmup_steps: int = 500
    max_grad_norm: float = 1.0
    min_snr_gamma: float | None = 5.0
    gradient_checkpointing: bool = False
    use_ema: bool = False
    ema_decay: float = 0.9999
    resume: bool = False
    device: str = "cuda"


@dataclass(frozen=True)
class TrainingPaths:
    final_dir: Path
    checkpoint_dir: Path
    data_dir: Path


@dataclass(frozen=True)
class TrainingRuntime:
    tokenizer: object
    text_encoder: object
    model: object
    scheduler: object
    optimizer: object
    ema_model: object | None
    lr_scheduler: object


@dataclass(frozen=True)
class DimensionInferenceConfig:
    checkpoint: str
    output_path: str
    data_dir: str
    scheduler_name: str | None = None
    guidance_scale: float = 3.0
    num_steps: int = 50
    device: str = "cuda"
    use_smoothing: bool = False
    seed: int | None = None


@dataclass(frozen=True)
class GlobalInferenceConfig:
    prompt: str
    output_path: str
    checkpoint_root_dir: str
    data_root_dir: str
    qwen_api_key: str | None = None
    model_dir: str | None = None
    scheduler_name: str | None = None
    guidance_scale: float = 2.0
    num_steps: int = 50
    smooth_window: int = 20
    device: str = "cuda"
    image_path: str | None = None
    mars_json_converter: str = "direct"


@dataclass(frozen=True)
class QwenConfig:
    model: str
    base_url: str


@dataclass(frozen=True)
class DimensionPipelineConfig:
    prompt: str
    output_path: Path
    model_path: Path
    guidance_scale: float
    num_steps: int
    kernel_size: int
    sigma: float


@dataclass(frozen=True)
class GlobalResolvedConfig:
    output_path: Path
    image_path: str | None
    api_key: str
    kernel_size: int
    sigma: float
    converter_name: str
    model_dir: str
