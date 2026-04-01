"""Flow Matching training for text-conditioned trajectory diffusion.

This implementation follows the continuous-time linear Gaussian interpolation used
in the original Flow Matching paper:

    x_t = (1 - sigma_t) * x_data + sigma_t * x_noise
    u_t = x_noise - x_data

We keep the project aligned with diffusers by using:
- ``StableAudioDiTModel`` as the denoiser
- ``FlowMatchEulerDiscreteScheduler`` as the scheduler family for inference
- the scheduler ``shift`` convention to map uniform time samples onto the same
  sigma parameterization used during sampling

Training itself remains component-level rather than pipeline-level. This matches
official diffusers practice: pipelines are inference wrappers, while training is
performed with the underlying model, scheduler, optimizer, and utilities.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def run_flowmatch_training_step(
    *,
    model,
    scheduler,
    clean: torch.Tensor,
    text_features: dict,
    min_snr_gamma: float | None = None,
) -> torch.Tensor:
    """Run one Flow Matching training step.

    The model learns a velocity field over a continuous path between clean data
    and Gaussian noise. Continuous times are sampled uniformly, then optionally
    remapped with the diffusers scheduler ``shift`` so that training and
    inference use the same sigma convention.
    """
    noise = torch.randn_like(clean)
    sigmas = _sample_sigmas(
        batch_size=clean.shape[0],
        scheduler=scheduler,
        device=clean.device,
        dtype=torch.float32,
    )
    timesteps = _sigma_to_timestep(sigmas=sigmas, scheduler=scheduler).to(device=clean.device)
    noisy = _mix_linear_path(clean=clean, noise=noise, sigmas=sigmas)
    target = noise - clean
    model_output = model(
        noisy,
        timestep=timesteps,
        encoder_hidden_states=text_features["encoder_hidden_states"],
        global_hidden_states=text_features["global_hidden_states"],
        encoder_attention_mask=text_features["encoder_attention_mask"],
    ).sample
    return F.mse_loss(model_output.float(), target.float())


def _sample_sigmas(*, batch_size: int, scheduler, device, dtype) -> torch.Tensor:
    """Sample continuous sigma values from U(0, 1), then apply scheduler shift."""
    times = torch.rand(batch_size, device=device, dtype=dtype).clamp_(1e-5, 1.0 - 1e-5)
    shift = float(getattr(scheduler.config, "shift", 1.0))
    if shift != 1.0:
        times = shift * times / (1.0 + (shift - 1.0) * times)
    return times


def _sigma_to_timestep(*, sigmas: torch.Tensor, scheduler) -> torch.Tensor:
    return sigmas * float(scheduler.config.num_train_timesteps)


def _mix_linear_path(*, clean: torch.Tensor, noise: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Construct the linear Gaussian interpolation path x_t."""
    while sigmas.ndim < clean.ndim:
        sigmas = sigmas.unsqueeze(-1)
    sigmas = sigmas.to(device=clean.device, dtype=clean.dtype)
    return sigmas * noise + (1.0 - sigmas) * clean
