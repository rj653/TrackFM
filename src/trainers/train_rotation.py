"""Rotation trajectory diffusion training entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import ROTATION_SPEC
from src.diffusion.train_runner import run_dimension_training


def run_rotation_training(**kwargs):
    """Train the rotation trajectory model."""

    return run_dimension_training(spec=ROTATION_SPEC, **kwargs)
