"""Opacity trajectory diffusion inference entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import OPACITY_SPEC
from src.diffusion.infer_runner import run_dimension_inference


def run_opacity_inference(**kwargs):
    """Generate opacity trajectories."""

    return run_dimension_inference(spec=OPACITY_SPEC, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    run_opacity_inference()
