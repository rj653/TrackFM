"""Shared inference runner for per-dimension trajectory generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch

from src.diffusion.pipeline import TrajectoryTextPipeline
from src.runtime_configs import DimensionInferenceConfig
from src.utils.smoothing import smooth_trajectory_gaussian


def run_dimension_inference(
    *,
    spec,
    prompts: Sequence[str],
    checkpoint: str,
    output_path: str,
    data_dir: str,
    scheduler_name: str | None = None,
    guidance_scale: float = 3.0,
    num_steps: int = 50,
    device: str = "cuda",
    use_smoothing: bool = False,
    seed: int | None = None,
):
    """Generate trajectories for a single dimension."""

    config = DimensionInferenceConfig(
        checkpoint=checkpoint,
        output_path=output_path,
        data_dir=data_dir,
        scheduler_name=scheduler_name,
        guidance_scale=float(guidance_scale),
        num_steps=int(num_steps),
        device=device,
        use_smoothing=bool(use_smoothing),
        seed=seed,
    )
    pipeline = TrajectoryTextPipeline.from_checkpoint(
        config.checkpoint,
        data_dir=config.data_dir,
        scheduler_name=config.scheduler_name,
        device=config.device,
    )
    _validate_pipeline_dimension(spec, pipeline.metadata)

    generator = None
    target_device = pipeline.transformer.device
    if config.seed is not None:
        generator = torch.Generator(device=target_device.type).manual_seed(int(config.seed))

    trajectories = pipeline(
        list(prompts),
        num_inference_steps=config.num_steps,
        guidance_scale=config.guidance_scale,
        generator=generator,
    )
    if config.use_smoothing:
        trajectories = smooth_trajectory_gaussian(trajectories)

    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trajectories, output)

    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "dimension": spec.name,
                "checkpoint": config.checkpoint,
                "prompts": list(prompts),
                "scheduler_class": pipeline.scheduler.__class__.__name__,
                "guidance_scale": config.guidance_scale,
                "num_inference_steps": config.num_steps,
                "shape": list(trajectories.shape),
                "use_smoothing": config.use_smoothing,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "output_path": str(output),
        "metadata_path": str(metadata_path),
        "shape": tuple(trajectories.shape),
    }


def _validate_pipeline_dimension(spec, metadata: dict) -> None:
    expected_dimension = str(spec.name).strip().lower()
    actual_dimension = str(metadata.get("dimension", "")).strip().lower()
    if actual_dimension != expected_dimension:
        raise ValueError(
            f"Checkpoint dimension mismatch: expected '{expected_dimension}', got '{actual_dimension or 'unknown'}'."
        )

    expected_channels = int(spec.channels)
    actual_channels = int(metadata.get("traj_channels", -1))
    if actual_channels != expected_channels:
        raise ValueError(
            f"Checkpoint channel mismatch for '{expected_dimension}': "
            f"expected {expected_channels}, got {actual_channels}."
        )
