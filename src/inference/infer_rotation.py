"""Rotation trajectory diffusion inference entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import ROTATION_SPEC
from src.diffusion.infer_runner import run_dimension_inference


def run_rotation_inference(**kwargs):
    """Generate rotation trajectories."""

    return run_dimension_inference(spec=ROTATION_SPEC, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    run_rotation_inference()
