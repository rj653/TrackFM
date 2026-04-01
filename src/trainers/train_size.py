"""Size trajectory diffusion training entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import SIZE_SPEC
from src.diffusion.train_runner import run_dimension_training


def run_size_training(**kwargs):
    """Train the size trajectory model."""

    return run_dimension_training(spec=SIZE_SPEC, **kwargs)
