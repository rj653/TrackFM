"""DDPM training for text-conditioned trajectory diffusion.

This follows the standard diffusers DDPM recipe:
- sample integer timesteps uniformly
- add Gaussian noise with ``DDPMScheduler.add_noise``
- predict epsilon
- optimize mean squared error

When ``min_snr_gamma`` is provided, the loss uses min-SNR weighting, which is a
common stabilization trick in official diffusers training examples.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def run_ddpm_training_step(
    *,
    model,
    scheduler,
    clean: torch.Tensor,
    text_features: dict,
    min_snr_gamma: float | None = None,
) -> torch.Tensor:
    """Run one DDPM epsilon-prediction training step."""
    noise = torch.randn_like(clean)
    timesteps = torch.randint(
        0,
        scheduler.config.num_train_timesteps,
        (clean.shape[0],),
        device=clean.device,
        dtype=torch.long,
    )
    noisy = scheduler.add_noise(clean, noise, timesteps)
    model_output = model(
        noisy,
        timestep=timesteps,
        encoder_hidden_states=text_features["encoder_hidden_states"],
        global_hidden_states=text_features["global_hidden_states"],
        encoder_attention_mask=text_features["encoder_attention_mask"],
    ).sample
    return _compute_ddpm_loss(
        model_output=model_output,
        target=noise,
        scheduler=scheduler,
        timesteps=timesteps,
        min_snr_gamma=min_snr_gamma,
    )


def _compute_ddpm_loss(
    *,
    model_output: torch.Tensor,
    target: torch.Tensor,
    scheduler,
    timesteps: torch.Tensor,
    min_snr_gamma: float | None,
) -> torch.Tensor:
    per_sample_loss = F.mse_loss(model_output.float(), target.float(), reduction="none")
    per_sample_loss = per_sample_loss.reshape(per_sample_loss.shape[0], -1).mean(dim=1)
    if min_snr_gamma is None:
        return per_sample_loss.mean()
    snr = _compute_snr(scheduler=scheduler, timesteps=timesteps)
    weights = torch.minimum(snr, torch.full_like(snr, float(min_snr_gamma))) / snr.clamp_min(1e-8)
    return (per_sample_loss * weights).mean()


def _compute_snr(*, scheduler, timesteps: torch.Tensor) -> torch.Tensor:
    alphas_cumprod = scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    alpha = alphas_cumprod[timesteps]
    sigma = (1.0 - alpha).clamp_min(1e-8)
    return alpha / sigma
