from __future__ import annotations

import torch


def resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        device_obj = device
    else:
        normalized = str(device).strip().lower()
        if not normalized:
            raise ValueError("device must be a non-empty string.")
        device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    return device_obj


def resolve_map_location(
    map_location: str | torch.device | None,
    *,
    device: str | torch.device,
) -> torch.device:
    if map_location is None:
        return resolve_device(device)
    return resolve_device(map_location)


def move_optimizer_to_device(optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


__all__ = ["move_optimizer_to_device", "resolve_device", "resolve_map_location"]
