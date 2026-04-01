"""Custom diffusers pipeline for text-conditioned trajectory generation."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Sequence

import torch
from diffusers import DiffusionPipeline, StableAudioDiTModel

from src.diffusion.scheduler_factory import (
    create_inference_scheduler,
    normalize_training_mode,
)
from src.diffusion.text_encoder import build_text_encoder, encode_prompts
from src.utils.device import resolve_device
from src.utils.normalization import TrajectoryNormalizer


class TrajectoryTextPipeline(DiffusionPipeline):
    """Minimal text-conditioned trajectory diffusion pipeline."""

    def __init__(
        self,
        *,
        transformer: StableAudioDiTModel,
        scheduler,
        tokenizer,
        text_encoder,
        metadata: dict,
        normalizer: TrajectoryNormalizer,
    ) -> None:
        super().__init__()
        self.register_modules(
            transformer=transformer,
            scheduler=scheduler,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
        )
        self.metadata = metadata
        self.normalizer = normalizer

    def to(self, device):  # type: ignore[override]
        """Move the runtime modules without relying on DiffusionPipeline component checks."""

        device_obj = resolve_device(device)
        self.transformer.to(device_obj)
        self.text_encoder.to(device_obj)
        return self

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str,
        *,
        data_dir: str,
        scheduler_name: str | None = None,
        device: str = "cuda",
    ) -> "TrajectoryTextPipeline":
        checkpoint_path = Path(checkpoint_dir)
        _validate_checkpoint_layout(checkpoint_path)
        metadata = _load_metadata(checkpoint_path / "model_metadata.json")
        training_mode = normalize_training_mode(metadata["training_mode"])

        device_obj = resolve_device(device)
        tokenizer, text_encoder, _ = build_text_encoder(
            metadata["text_encoder_name_or_path"],
            device=device_obj,
        )
        transformer = StableAudioDiTModel.from_pretrained(checkpoint_path / "transformer")
        base_scheduler = _load_base_scheduler(training_mode, checkpoint_path / "scheduler")
        scheduler = create_inference_scheduler(
            training_mode,
            scheduler_name,
            config=base_scheduler.config,
        )

        normalizer = TrajectoryNormalizer(data_dir)
        normalizer.load_stats()

        pipe = cls(
            transformer=transformer,
            scheduler=scheduler,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            metadata=metadata,
            normalizer=normalizer,
        )
        return pipe.to(device_obj)

    @torch.no_grad()
    def __call__(
        self,
        prompts: Sequence[str],
        *,
        num_inference_steps: int = 50,
        guidance_scale: float = 3.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        prompts = _normalize_prompts(prompts)
        _validate_inference_args(
            metadata=self.metadata,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )
        device = self.transformer.device
        batch_size = len(prompts)

        cond = encode_prompts(
            prompts=prompts,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            device=device,
        )
        use_cfg = guidance_scale > 1.0
        if use_cfg:
            uncond = encode_prompts(
                prompts=[""] * batch_size,
                tokenizer=self.tokenizer,
                text_encoder=self.text_encoder,
                device=device,
            )
            cfg_features = _merge_cfg_features(uncond, cond)

        channels = int(self.metadata["traj_channels"])
        sample_size = int(self.metadata["sample_size"])
        latents = torch.randn(
            batch_size,
            channels,
            sample_size,
            device=device,
            generator=generator,
            dtype=self.transformer.dtype,
        )

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        for timestep in self.progress_bar(self.scheduler.timesteps):
            latent_model_input = latents
            if use_cfg:
                latent_model_input = torch.cat([latents, latents], dim=0)

            if hasattr(self.scheduler, "scale_model_input"):
                latent_model_input = self.scheduler.scale_model_input(
                    latent_model_input,
                    timestep,
                )

            timestep_batch = _expand_timestep(timestep, latent_model_input.shape[0], device)
            if use_cfg:
                model_output = self.transformer(
                    latent_model_input,
                    timestep=timestep_batch,
                    encoder_hidden_states=cfg_features["encoder_hidden_states"],
                    global_hidden_states=cfg_features["global_hidden_states"],
                    encoder_attention_mask=cfg_features["encoder_attention_mask"],
                ).sample
                pred_uncond, pred_cond = model_output.chunk(2)
                model_output = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                model_output = self.transformer(
                    latent_model_input,
                    timestep=timestep_batch,
                    encoder_hidden_states=cond["encoder_hidden_states"],
                    global_hidden_states=cond["global_hidden_states"],
                    encoder_attention_mask=cond["encoder_attention_mask"],
                ).sample

            latents = _scheduler_step(
                self.scheduler,
                model_output,
                timestep,
                latents,
                generator=generator,
            )

        normalized = latents.permute(0, 2, 1).contiguous()
        return self.normalizer.denormalize_mean_std(normalized).cpu()


def _validate_checkpoint_layout(checkpoint_path: Path) -> None:
    required_paths = (
        checkpoint_path / "model_metadata.json",
        checkpoint_path / "transformer",
        checkpoint_path / "scheduler",
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(f"Incomplete checkpoint layout. Missing: {missing_text}")


def _load_metadata(metadata_path: Path) -> dict:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required_keys = {
        "dimension",
        "training_mode",
        "traj_channels",
        "sample_size",
        "text_encoder_name_or_path",
        "normalization_method",
    }
    missing = sorted(required_keys - set(metadata))
    if missing:
        raise ValueError(f"Checkpoint metadata is missing keys: {', '.join(missing)}")
    if metadata["normalization_method"] != "mean_std":
        raise ValueError(
            f"Unsupported normalization_method '{metadata['normalization_method']}'. Expected 'mean_std'."
        )
    return metadata


def _validate_inference_args(*, metadata: dict, num_inference_steps: int, guidance_scale: float) -> None:
    if int(metadata["traj_channels"]) <= 0:
        raise ValueError("Checkpoint traj_channels must be positive.")
    if int(metadata["sample_size"]) != 60:
        raise ValueError(f"Unsupported sample_size '{metadata['sample_size']}'. Expected 60.")
    if int(num_inference_steps) <= 0:
        raise ValueError("num_inference_steps must be positive.")
    if float(guidance_scale) < 0.0:
        raise ValueError("guidance_scale must be non-negative.")


def _load_base_scheduler(training_mode: str, scheduler_dir: Path):
    if normalize_training_mode(training_mode) == "ddpm":
        from diffusers import DDPMScheduler

        return DDPMScheduler.from_pretrained(scheduler_dir)
    from diffusers import FlowMatchEulerDiscreteScheduler

    return FlowMatchEulerDiscreteScheduler.from_pretrained(scheduler_dir)


def _expand_timestep(
    timestep: torch.Tensor | float,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(timestep, torch.Tensor):
        if timestep.ndim == 0:
            return timestep.to(device).expand(batch_size)
        return timestep.to(device)
    return torch.full((batch_size,), float(timestep), device=device, dtype=torch.float32)


def _scheduler_step(scheduler, model_output, timestep, sample, *, generator=None):
    step_signature = inspect.signature(scheduler.step)
    kwargs = {}
    if "generator" in step_signature.parameters and generator is not None:
        kwargs["generator"] = generator
    output = scheduler.step(model_output, timestep, sample, **kwargs)
    return output.prev_sample


def _merge_cfg_features(uncond: dict, cond: dict) -> dict:
    keys = (
        "encoder_hidden_states",
        "global_hidden_states",
        "encoder_attention_mask",
    )
    merged = {}
    for key in keys:
        uncond_value = uncond[key]
        cond_value = cond[key]
        if uncond_value.ndim != cond_value.ndim:
            raise ValueError(
                f"CFG conditioning rank mismatch for '{key}': "
                f"uncond={tuple(uncond_value.shape)} cond={tuple(cond_value.shape)}"
            )
        if uncond_value.shape[1:] != cond_value.shape[1:]:
            raise ValueError(
                f"CFG conditioning shape mismatch for '{key}': "
                f"uncond={tuple(uncond_value.shape)} cond={tuple(cond_value.shape)}. "
                "This usually means conditional and unconditional prompts were tokenized to different lengths."
            )
        merged[key] = torch.cat([uncond_value, cond_value], dim=0)
    return merged


def _normalize_prompts(prompts: Sequence[str]) -> list[str]:
    cleaned = [prompt.strip() for prompt in prompts if prompt and prompt.strip()]
    if not cleaned:
        raise ValueError("At least one non-empty prompt is required.")
    return cleaned
