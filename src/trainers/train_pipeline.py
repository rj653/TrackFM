"""Shared trajectory diffusion training entrypoint."""

from __future__ import annotations

from src.diffusion.train_runner import run_dimension_training


def run_training(*, spec, **kwargs):
    """Train a dimension-specific trajectory diffusion model."""

    return run_dimension_training(spec=spec, **kwargs)
