"""Trajectory smoothing utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def smooth_trajectory_gaussian(
    traj: torch.Tensor,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Apply 1D Gaussian smoothing over the time axis for [B, T, C] trajectories."""

    batch_size, frames, channels = traj.shape
    device = traj.device

    x = traj.permute(0, 2, 1).reshape(-1, 1, frames)
    radius = kernel_size // 2
    x_coord = torch.arange(kernel_size, dtype=torch.float32, device=device) - radius
    kernel = torch.exp(-(x_coord**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, -1)

    x_pad = F.pad(x, (radius, radius), mode="replicate")
    out = F.conv1d(x_pad, kernel)
    return out.reshape(batch_size, channels, frames).permute(0, 2, 1)
