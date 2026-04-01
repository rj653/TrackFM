"""Position trajectory diffusion training entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import POSITION_SPEC
from src.diffusion.train_runner import run_dimension_training


def run_position_training(**kwargs):
    """Train the position trajectory model."""

    return run_dimension_training(spec=POSITION_SPEC, **kwargs)
