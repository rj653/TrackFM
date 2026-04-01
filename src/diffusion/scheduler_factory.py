"""Scheduler normalization and factory helpers."""

from __future__ import annotations

from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    FlowMatchEulerDiscreteScheduler,
    FlowMatchHeunDiscreteScheduler,
)

DEFAULT_DDPM_INFERENCE_SCHEDULER = "ddim"
DEFAULT_FLOWMATCH_INFERENCE_SCHEDULER = "flow_euler"

DDPM_FAMILY = {"ddpm", "ddim", "dpm_solver"}
FLOWMATCH_FAMILY = {"flow_euler", "flow_heun"}
ALL_INFERENCE_SCHEDULERS = DDPM_FAMILY | FLOWMATCH_FAMILY


def normalize_training_mode(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "ddpm": "ddpm",
        "flowmatch": "flowmatch",
        "flow_match": "flowmatch",
        "flow": "flowmatch",
    }
    if normalized not in aliases:
        raise ValueError("Unsupported training mode. Expected 'ddpm' or 'flowmatch'.")
    return aliases[normalized]


def normalize_scheduler_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "ddpm": "ddpm",
        "ddim": "ddim",
        "dpm_solver": "dpm_solver",
        "dpmsolver": "dpm_solver",
        "dpm++": "dpm_solver",
        "flow_euler": "flow_euler",
        "flowmatch": "flow_euler",
        "flow": "flow_euler",
        "flow_heun": "flow_heun",
    }
    if normalized not in aliases:
        supported = ", ".join(sorted(ALL_INFERENCE_SCHEDULERS))
        raise ValueError(f"Unsupported scheduler '{name}'. Expected one of: {supported}")
    return aliases[normalized]


def default_inference_scheduler_for_mode(training_mode: str) -> str:
    training_mode = normalize_training_mode(training_mode)
    if training_mode == "ddpm":
        return DEFAULT_DDPM_INFERENCE_SCHEDULER
    return DEFAULT_FLOWMATCH_INFERENCE_SCHEDULER


def create_training_scheduler(training_mode: str, *, num_train_timesteps: int = 1000):
    """Create the scheduler used during training."""

    training_mode = normalize_training_mode(training_mode)
    if training_mode == "ddpm":
        return DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon",
        )
    return FlowMatchEulerDiscreteScheduler(num_train_timesteps=num_train_timesteps)


def create_inference_scheduler(training_mode: str, scheduler_name: str | None, *, config):
    """Create a compatible inference scheduler from a saved training config."""

    training_mode = normalize_training_mode(training_mode)
    chosen = normalize_scheduler_name(
        scheduler_name or default_inference_scheduler_for_mode(training_mode)
    )
    validate_scheduler_for_mode(training_mode, chosen)

    if chosen == "ddpm":
        return DDPMScheduler.from_config(config)
    if chosen == "ddim":
        return DDIMScheduler.from_config(config)
    if chosen == "dpm_solver":
        return DPMSolverMultistepScheduler.from_config(config)
    if chosen == "flow_euler":
        return FlowMatchEulerDiscreteScheduler.from_config(config)
    return FlowMatchHeunDiscreteScheduler.from_config(config)


def validate_scheduler_for_mode(training_mode: str, scheduler_name: str) -> None:
    """Ensure an inference scheduler matches the checkpoint family."""

    training_mode = normalize_training_mode(training_mode)
    scheduler_name = normalize_scheduler_name(scheduler_name)
    if training_mode == "ddpm" and scheduler_name not in DDPM_FAMILY:
        raise ValueError(
            f"Checkpoint trained with '{training_mode}' cannot use '{scheduler_name}'. "
            "Allowed schedulers: ddpm, ddim, dpm_solver."
        )
    if training_mode == "flowmatch" and scheduler_name not in FLOWMATCH_FAMILY:
        raise ValueError(
            f"Checkpoint trained with '{training_mode}' cannot use '{scheduler_name}'. "
            "Allowed schedulers: flow_euler, flow_heun."
        )
