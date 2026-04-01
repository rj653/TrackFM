"""Position trajectory diffusion inference entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import POSITION_SPEC
from src.diffusion.infer_runner import run_dimension_inference


def run_position_inference(**kwargs):
    """Generate position trajectories."""

    return run_dimension_inference(spec=POSITION_SPEC, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    run_position_inference()
