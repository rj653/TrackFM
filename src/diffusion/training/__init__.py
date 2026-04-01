"""Per-mode trajectory training step implementations."""

from src.diffusion.training.ddpm import run_ddpm_training_step
from src.diffusion.training.flowmatch import run_flowmatch_training_step


def run_training_step(*, training_mode: str, **kwargs):
    if training_mode == "ddpm":
        return run_ddpm_training_step(**kwargs)
    if training_mode == "flowmatch":
        return run_flowmatch_training_step(**kwargs)
    raise ValueError(f"Unsupported training mode: {training_mode}")


__all__ = [
    "run_ddpm_training_step",
    "run_flowmatch_training_step",
    "run_training_step",
]
