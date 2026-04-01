"""Opacity trajectory diffusion training entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import OPACITY_SPEC
from src.diffusion.train_runner import run_dimension_training


def run_opacity_training(**kwargs):
    """Train the opacity trajectory model."""

    return run_dimension_training(spec=OPACITY_SPEC, **kwargs)
