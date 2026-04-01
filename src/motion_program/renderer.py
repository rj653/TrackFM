"""Deterministic renderer from Motion Program to 60-frame trajectories."""

from __future__ import annotations

import math

import torch

from .schema import FRAME_COUNT, MotionEvent, MotionProgram


def render_program_to_fused_trajectory(program: MotionProgram) -> torch.Tensor:
    tensor = torch.zeros((1, FRAME_COUNT, 10), dtype=torch.float32)
    base = program.base_state
    tensor[:, :, 0:3] = torch.tensor(base.position0, dtype=torch.float32).view(1, 1, 3)
    tensor[:, :, 3:6] = torch.tensor(base.size0, dtype=torch.float32).view(1, 1, 3)
    tensor[:, :, 6:9] = torch.tensor(base.rotation0, dtype=torch.float32).view(1, 1, 3)
    tensor[:, :, 9] = float(base.opacity0)

    for event in program.sorted_events():
        _apply_event(tensor[0], event)

    _project_fused_trajectory(tensor[0])
    return tensor


def build_keyframe_json_from_program(
    program: MotionProgram,
    *,
    image_path: str | None = None,
) -> dict:
    fused = render_program_to_fused_trajectory(program)[0]
    return {
        "width": int(program.width),
        "height": int(program.height),
        "time": float(program.time),
        "name": str(program.name),
        "metadata": {
            "frame_count": int(program.frame_count),
            "generator": "motion_program_v2",
            "version": program.version,
        },
        "layers": [
            {
                "type": "sprite",
                "data": {
                    "position": fused[:, 0:3].tolist(),
                    "size": fused[:, 3:6].tolist(),
                    "rotation": fused[:, 6:9].tolist(),
                    "opacity": fused[:, 9].tolist(),
                    "visible": [1] * FRAME_COUNT,
                },
                "name": "motion_layer",
                "id": "0",
                "anchor": list(program.base_state.anchor),
                "img": image_path or program.base_state.img,
            }
        ],
    }


def _apply_event(track: torch.Tensor, event: MotionEvent) -> None:
    start = max(0, min(FRAME_COUNT - 1, int(event.start_frame)))
    end = max(start, min(FRAME_COUNT - 1, int(event.end_frame)))
    frame_idx = torch.arange(start, end + 1, dtype=torch.float32)
    denom = max(1.0, float(end - start))
    t = (frame_idx - float(start)) / denom

    if event.channel == "position":
        track[start : end + 1, 0:3] = _render_vec_values(event, t)
        return
    if event.channel == "size":
        track[start : end + 1, 3:6] = _render_vec_values(event, t)
        return
    if event.channel == "rotation":
        track[start : end + 1, 8] = _render_rotation_values(event, t)
        return
    if event.channel == "opacity":
        track[start : end + 1, 9] = _render_opacity_values(event, t)


def _smoothstep(t: torch.Tensor) -> torch.Tensor:
    return t * t * (3.0 - 2.0 * t)


def _render_vec_values(event: MotionEvent, t: torch.Tensor) -> torch.Tensor:
    start = torch.tensor(event.vec_a, dtype=torch.float32)
    end = torch.tensor(event.vec_b, dtype=torch.float32)
    if event.primitive == "hold":
        return start.unsqueeze(0).repeat(t.numel(), 1)
    if event.primitive == "linear":
        return start.unsqueeze(0) + (end - start).unsqueeze(0) * t.unsqueeze(-1)
    if event.primitive == "ease_in_out":
        eased = _smoothstep(t).unsqueeze(-1)
        return start.unsqueeze(0) + (end - start).unsqueeze(0) * eased
    if event.primitive == "oscillate":
        angles = 2.0 * math.pi * float(event.scalar_a) * t + float(event.scalar_b)
        return start.unsqueeze(0) + end.unsqueeze(0) * torch.sin(angles).unsqueeze(-1)
    return start.unsqueeze(0).repeat(t.numel(), 1)


def _render_rotation_values(event: MotionEvent, t: torch.Tensor) -> torch.Tensor:
    if event.primitive == "hold":
        return torch.full((t.numel(),), float(event.scalar_a), dtype=torch.float32)
    if event.primitive == "linear":
        return float(event.scalar_a) + (float(event.scalar_b) - float(event.scalar_a)) * t
    if event.primitive == "ease_in_out":
        eased = _smoothstep(t)
        return float(event.scalar_a) + (float(event.scalar_b) - float(event.scalar_a)) * eased
    if event.primitive == "oscillate":
        frequency = float(event.vec_a[0])
        phase = float(event.vec_a[1])
        center = float(event.scalar_a)
        amplitude = float(event.scalar_b)
        return center + amplitude * torch.sin(2.0 * math.pi * frequency * t + phase)
    return torch.full((t.numel(),), float(event.scalar_a), dtype=torch.float32)


def _render_opacity_values(event: MotionEvent, t: torch.Tensor) -> torch.Tensor:
    if event.primitive == "hold":
        return torch.full((t.numel(),), float(event.scalar_a), dtype=torch.float32)
    if event.primitive == "linear":
        return float(event.scalar_a) + (float(event.scalar_b) - float(event.scalar_a)) * t
    if event.primitive == "ease_in_out":
        eased = _smoothstep(t)
        return float(event.scalar_a) + (float(event.scalar_b) - float(event.scalar_a)) * eased
    if event.primitive == "blink":
        low = float(event.scalar_a)
        high = float(event.scalar_b)
        frequency = max(1e-4, float(event.vec_a[0]))
        duty_cycle = min(0.99, max(0.01, float(event.vec_a[1])))
        phase = float(event.vec_b[0])
        wave = torch.remainder(frequency * t + phase / (2.0 * math.pi), 1.0)
        return torch.where(wave < duty_cycle, torch.full_like(wave, high), torch.full_like(wave, low))
    if event.primitive == "oscillate":
        center = float(event.scalar_a)
        amplitude = float(event.scalar_b)
        frequency = max(1e-4, float(event.vec_a[0]))
        phase = float(event.vec_a[1])
        values = center + amplitude * torch.sin(2.0 * math.pi * frequency * t + phase)
        return values.clamp(0.0, 1.0)
    return torch.full((t.numel(),), float(event.scalar_a), dtype=torch.float32)


def _project_fused_trajectory(track: torch.Tensor) -> None:
    track[:, 3:6].clamp_(min=1e-4)
    track[:, 9].clamp_(0.0, 1.0)
    track[:, 8] = _unwrap_degrees(track[:, 8])


def _unwrap_degrees(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values
    radians = torch.deg2rad(values)
    delta = radians[1:] - radians[:-1]
    delta = torch.atan2(torch.sin(delta), torch.cos(delta))
    out = torch.empty_like(radians)
    out[0] = radians[0]
    out[1:] = out[0] + torch.cumsum(delta, dim=0)
    return torch.rad2deg(out)
