"""Size trajectory diffusion inference entrypoint."""

from __future__ import annotations

from src.diffusion.dimension_specs import SIZE_SPEC
from src.diffusion.infer_runner import run_dimension_inference


def run_size_inference(**kwargs):
    """Generate size trajectories."""

    return run_dimension_inference(spec=SIZE_SPEC, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    run_size_inference()
