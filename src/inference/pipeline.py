"""Official diffusers DiT image inference pipeline."""

from __future__ import annotations

import difflib
import json
import logging
from pathlib import Path
from typing import Sequence

import torch
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    DiTPipeline,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
)

from src.utils.device import resolve_device
from src.utils.huggingface import load_pretrained_once

logger = logging.getLogger(__name__)

SUPPORTED_SCHEDULERS = {
    "ddim": DDIMScheduler,
    "ddpm": DDPMScheduler,
    "dpm_solver": DPMSolverMultistepScheduler,
    "euler": EulerDiscreteScheduler,
    "euler_a": EulerAncestralDiscreteScheduler,
}


def _normalize_scheduler_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "ddim": "ddim",
        "ddpm": "ddpm",
        "dpm_solver": "dpm_solver",
        "dpmsolver": "dpm_solver",
        "dpm++": "dpm_solver",
        "dpm_solver++": "dpm_solver",
        "euler": "euler",
        "euler_a": "euler_a",
        "euler_ancestral": "euler_a",
    }
    if normalized not in aliases:
        choices = ", ".join(sorted(SUPPORTED_SCHEDULERS))
        raise ValueError(f"Unsupported scheduler '{name}'. Expected one of: {choices}")
    return aliases[normalized]


def build_official_dit_scheduler(pipe: DiTPipeline, scheduler_name: str):
    """Swap the official DiT pipeline scheduler from the current config."""

    normalized_name = _normalize_scheduler_name(scheduler_name)
    scheduler_cls = SUPPORTED_SCHEDULERS[normalized_name]
    return scheduler_cls.from_config(pipe.scheduler.config)


def _normalize_labels(prompts: Sequence[str]) -> list[str]:
    labels = [prompt.strip() for prompt in prompts if prompt and prompt.strip()]
    if not labels:
        raise ValueError("At least one non-empty ImageNet label is required.")
    return labels


def _build_label_error_message(pipe: DiTPipeline, labels: Sequence[str], exc: Exception) -> str:
    available_labels = sorted(pipe.labels.keys())
    suggestions: dict[str, list[str]] = {}
    for label in labels:
        if label in pipe.labels:
            continue
        matches = difflib.get_close_matches(label, available_labels, n=5, cutoff=0.5)
        if matches:
            suggestions[label] = matches

    details = [str(exc)]
    if suggestions:
        details.append("Closest available labels:")
        for label, matches in suggestions.items():
            details.append(f"  {label}: {', '.join(matches)}")
    else:
        details.append("Use `pipe.labels` / known ImageNet labels exposed by the model.")
    return "\n".join(details)


def resolve_label_ids(pipe: DiTPipeline, prompts: Sequence[str]) -> list[int]:
    """Resolve user-provided labels into ImageNet class ids."""

    labels = _normalize_labels(prompts)
    try:
        return pipe.get_label_ids(labels)
    except ValueError as exc:
        raise ValueError(_build_label_error_message(pipe, labels, exc)) from exc


def _save_images(images: Sequence, prompts: Sequence[str], output_path: str) -> list[Path]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if len(images) == 1:
        images[0].save(output)
        return [output]

    saved_paths: list[Path] = []
    stem = output.stem
    suffix = output.suffix or ".png"
    for index, image in enumerate(images):
        prompt_slug = prompts[index].replace(" ", "_").replace("/", "_")
        target = output.with_name(f"{stem}_{index}_{prompt_slug}{suffix}")
        image.save(target)
        saved_paths.append(target)
    return saved_paths


def _save_metadata(
    *,
    output_path: str,
    model_id: str,
    prompts: Sequence[str],
    label_ids: Sequence[int],
    scheduler_name: str,
    num_inference_steps: int,
    guidance_scale: float,
    saved_images: Sequence[Path],
) -> Path:
    metadata_path = Path(output_path).with_suffix(".json")
    payload = {
        "model_id": model_id,
        "prompts": list(prompts),
        "label_ids": list(label_ids),
        "scheduler": scheduler_name,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "images": [str(path) for path in saved_images],
    }
    metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata_path


def run_inference(
    *,
    prompts: Sequence[str] | str,
    model_id: str,
    output_path: str,
    scheduler_name: str = "dpm_solver",
    num_steps: int = 50,
    guidance_scale: float = 4.0,
    local_files_only: bool = False,
    device: str = "cuda",
    seed: int | None = None,
):
    """Run official diffusers DiT image inference."""

    prompts = prompts if isinstance(prompts, list) else [prompts]
    prompts = _normalize_labels(prompts)

    device = resolve_device(device if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    num_steps = int(num_steps)
    guidance_scale = float(guidance_scale)
    local_files_only = bool(local_files_only)

    logger.info("Using device: %s", device)
    logger.info("Loading official diffusers DiT model from %s", model_id)
    pipe = load_pretrained_once(
        DiTPipeline.from_pretrained,
        model_id,
        torch_dtype=torch_dtype,
        local_files_only=local_files_only,
    )
    pipe.scheduler = build_official_dit_scheduler(pipe, scheduler_name)
    pipe = pipe.to(device)
    logger.info("Loaded pipeline with scheduler: %s", pipe.scheduler.__class__.__name__)

    label_ids = resolve_label_ids(pipe, prompts)
    logger.info("Resolved labels: %s", list(zip(prompts, label_ids)))

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device.type).manual_seed(int(seed))
        logger.info("Using seed: %s", seed)

    output = pipe(
        class_labels=label_ids,
        guidance_scale=guidance_scale,
        generator=generator,
        num_inference_steps=num_steps,
        output_type="pil",
    )

    saved_images = _save_images(output.images, prompts, output_path)
    metadata_path = _save_metadata(
        output_path=output_path,
        model_id=model_id,
        prompts=prompts,
        label_ids=label_ids,
        scheduler_name=_normalize_scheduler_name(scheduler_name),
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        saved_images=saved_images,
    )

    logger.info("Saved %s image(s)", len(saved_images))
    for path in saved_images:
        logger.info("Image saved to: %s", path)
    logger.info("Metadata saved to: %s", metadata_path)
