from __future__ import annotations

from pathlib import Path

import torch


def load_trajectory_tensor(
    path: str | Path,
    *,
    dimension: str,
    channels: int,
) -> tuple[torch.Tensor, list[str]]:
    pt_path = Path(path)
    if pt_path.is_dir():
        raise ValueError(
            f"{pt_path} is a model checkpoint directory, not a trajectory .pt file. "
            f"Run infer-{dimension} first and visualize the saved output tensor."
        )

    data = torch.load(pt_path, map_location="cpu")
    prompts: list[str] = []

    if isinstance(data, torch.Tensor):
        trajectories = data
    elif isinstance(data, dict):
        prompts = [str(item) for item in data.get("prompts", [])]
        trajectories = data.get("trajectories", data.get(dimension))
        if trajectories is None:
            _raise_for_non_trajectory_payload(pt_path, data)
            raise ValueError(f"Unsupported .pt payload for {dimension}: {sorted(data.keys())}")
    else:
        raise TypeError(f"Unsupported .pt payload type: {type(data).__name__}")

    if not isinstance(trajectories, torch.Tensor):
        raise TypeError(f"{pt_path} does not contain a tensor trajectory payload.")
    if trajectories.ndim == 2:
        trajectories = trajectories.unsqueeze(0)
    if trajectories.ndim != 3 or trajectories.shape[2] != channels:
        raise ValueError(
            f"Expected {dimension} trajectories with shape (B, T, {channels}), got {tuple(trajectories.shape)}."
        )
    return trajectories.detach().cpu(), prompts


def _raise_for_non_trajectory_payload(pt_path: Path, data: dict) -> None:
    if {"metadata", "transformer_config", "transformer_state_dict", "scheduler_config"}.issubset(data):
        raise ValueError(
            f"{pt_path} is a model bundle .pt, not a generated trajectory. "
            "Use a result file from infer-position/size/rotation/opacity or infer-global."
        )
    if "optimizer_state_dict" in data or {"epoch", "global_step"}.issubset(data):
        raise ValueError(
            f"{pt_path} is training_state.pt, not a generated trajectory. "
            "Checkpoint .pt files only store training state; run inference first."
        )
