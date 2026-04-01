"""Compile per-layer keyframe JSON into Motion Program v2."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from .schema import FRAME_COUNT, MAX_EVENT_SLOTS, BaseState, MotionEvent, MotionProgram

POSITION_EPS = 0.03
SIZE_EPS = 0.02
ROTATION_EPS = 1.5
OPACITY_EPS = 0.03
OSCILLATE_ZERO_CROSSINGS = 3


def compile_keyframe_json_to_program(payload: dict[str, Any], *, image_path: str | None = None) -> MotionProgram:
    layers = list(payload.get("layers") or [])
    layer = next(
        (item for item in layers if isinstance(item, dict) and item.get("type") == "sprite"),
        None,
    )
    if layer is None:
        raise ValueError("Motion Program compiler only supports keyframe JSON with one sprite layer.")

    data = dict(layer.get("data") or {})
    position = _to_np(data.get("position"), shape=(FRAME_COUNT, 3))
    size = _to_np(data.get("size"), shape=(FRAME_COUNT, 3))
    rotation = _to_np(data.get("rotation"), shape=(FRAME_COUNT, 3))
    opacity = _to_np(data.get("opacity"), shape=(FRAME_COUNT,))

    rotation[:, 2] = _unwrap_degrees(rotation[:, 2])

    base_state = BaseState(
        position0=position[0].tolist(),
        size0=size[0].tolist(),
        rotation0=rotation[0].tolist(),
        opacity0=float(opacity[0]),
        anchor=[float(x) for x in list(layer.get("anchor") or [0.5, 0.5])[:2]],
        img=image_path or str(layer.get("img") or "generated"),
    )

    events: list[MotionEvent] = []
    events.extend(_compile_vector_events("position", position, eps=POSITION_EPS))
    events.extend(_compile_vector_events("size", size, eps=SIZE_EPS))
    events.extend(_compile_scalar_events("rotation", rotation[:, 2], eps=ROTATION_EPS))
    events.extend(_compile_scalar_events("opacity", opacity, eps=OPACITY_EPS))
    events = sorted(
        [event for event in events if event.active],
        key=lambda event: (event.channel, event.start_frame, event.primitive),
    )[:MAX_EVENT_SLOTS]

    return MotionProgram(
        version="v2",
        width=int(payload.get("width", 400)),
        height=int(payload.get("height", 400)),
        time=float(payload.get("time", 2.0)),
        frame_count=FRAME_COUNT,
        name=str(payload.get("name") or Path(str(layer.get("img") or "generated")).stem),
        base_state=base_state,
        events=events,
    )


def _compile_vector_events(channel: str, values: torch.Tensor, *, eps: float) -> list[MotionEvent]:
    if float(torch.linalg.vector_norm(values - values[0], dim=1).max()) <= eps:
        return [MotionEvent(True, channel, "hold", 0, FRAME_COUNT - 1, vec_a=values[0].tolist())]
    segments = _split_segments(values)
    return [_fit_vector_segment(channel, values[start : end + 1], start, end) for start, end in segments]


def _compile_scalar_events(channel: str, values: torch.Tensor, *, eps: float) -> list[MotionEvent]:
    if channel == "opacity" and _is_blink(values):
        return [_fit_blink_event(values)]
    if float(torch.max(torch.abs(values - values[0])).item()) <= eps:
        return [MotionEvent(True, channel, "hold", 0, FRAME_COUNT - 1, scalar_a=float(values[0]))]
    segments = _split_segments(values.view(-1, 1))
    return [_fit_scalar_segment(channel, values[start : end + 1], start, end) for start, end in segments]


def _split_segments(values: torch.Tensor) -> list[tuple[int, int]]:
    velocity = values[1:] - values[:-1]
    if velocity.numel() == 0 or velocity.shape[0] < 2:
        return [(0, FRAME_COUNT - 1)]
    acceleration = velocity[1:] - velocity[:-1]
    energy = torch.linalg.vector_norm(acceleration, dim=1)
    peak_idx = int(torch.argmax(energy).item())
    peak_energy = float(energy[peak_idx])
    mean_energy = float(torch.mean(energy))
    if peak_energy <= 1e-6:
        return [(0, FRAME_COUNT - 1)]
    if peak_energy / (mean_energy + 1e-8) < 3.0:
        return [(0, FRAME_COUNT - 1)]
    split = peak_idx + 1
    if split <= 5 or split >= FRAME_COUNT - 5:
        return [(0, FRAME_COUNT - 1)]
    return [(0, split), (split, FRAME_COUNT - 1)]


def _fit_vector_segment(channel: str, values: torch.Tensor, start: int, end: int) -> MotionEvent:
    if _is_oscillate(values):
        center = values.mean(dim=0)
        amplitude = torch.max(torch.abs(values - center), dim=0).values
        frequency = _estimate_frequency(values)
        phase = _estimate_phase(values[:, 0] - center[0])
        return MotionEvent(
            True,
            channel,
            "oscillate",
            start,
            end,
            vec_a=center.tolist(),
            vec_b=amplitude.tolist(),
            scalar_a=frequency,
            scalar_b=phase,
        )
    primitive = _choose_curve_primitive(values)
    return MotionEvent(True, channel, primitive, start, end, vec_a=values[0].tolist(), vec_b=values[-1].tolist())


def _fit_scalar_segment(channel: str, values: torch.Tensor, start: int, end: int) -> MotionEvent:
    if _is_oscillate(values.view(-1, 1)):
        center = float(values.mean())
        amplitude = float(torch.max(torch.abs(values - center)))
        frequency = _estimate_frequency(values.view(-1, 1))
        phase = _estimate_phase(values - center)
        return MotionEvent(
            True,
            channel,
            "oscillate",
            start,
            end,
            vec_a=[frequency, phase, 0.0],
            scalar_a=center,
            scalar_b=amplitude,
        )
    primitive = _choose_curve_primitive(values.reshape(-1, 1))
    return MotionEvent(True, channel, primitive, start, end, scalar_a=float(values[0]), scalar_b=float(values[-1]))


def _fit_blink_event(values: torch.Tensor) -> MotionEvent:
    low = float(torch.min(values))
    high = float(torch.max(values))
    binary = (values > (low + high) / 2.0).to(dtype=torch.float32)
    transitions = int(torch.abs(binary[1:] - binary[:-1]).sum().item())
    cycles = max(1, transitions // 2)
    frequency = cycles / max(1.0, FRAME_COUNT - 1)
    duty_cycle = float(binary.mean())
    return MotionEvent(
        True,
        "opacity",
        "blink",
        0,
        FRAME_COUNT - 1,
        vec_a=[frequency, duty_cycle, 0.0],
        scalar_a=low,
        scalar_b=high,
    )


def _choose_curve_primitive(values: torch.Tensor) -> str:
    t = torch.linspace(0.0, 1.0, steps=values.shape[0], dtype=torch.float32).view(-1, 1)
    linear = values[0] + (values[-1] - values[0]) * t
    ease = values[0] + (values[-1] - values[0]) * (t * t * (3.0 - 2.0 * t))
    linear_err = float(torch.mean((values - linear) ** 2))
    ease_err = float(torch.mean((values - ease) ** 2))
    return "ease_in_out" if ease_err < linear_err else "linear"


def _is_oscillate(values: torch.Tensor) -> bool:
    centered = values - values.mean(dim=0, keepdim=True)
    primary = centered[:, 0]
    zero_crossings = int(torch.sum(torch.sign(primary[1:]) != torch.sign(primary[:-1])).item())
    if zero_crossings < OSCILLATE_ZERO_CROSSINGS:
        return False
    spectrum = torch.fft.rfft(primary)
    energy = spectrum.abs() ** 2
    if energy.shape[0] <= 2:
        return False
    dominant = float(torch.max(energy[1:]))
    total = float(torch.sum(energy[1:])) + 1e-8
    return dominant / total > 0.35


def _is_blink(values: torch.Tensor) -> bool:
    low = float(torch.min(values))
    high = float(torch.max(values))
    if high - low < 0.2:
        return False
    binary = torch.logical_or(torch.isclose(values, torch.tensor(low), atol=0.08), torch.isclose(values, torch.tensor(high), atol=0.08))
    transitions = int(torch.abs((values[1:] > (low + high) / 2.0).to(torch.int32) - (values[:-1] > (low + high) / 2.0).to(torch.int32)).sum().item())
    return bool(float(binary.to(torch.float32).mean()) > 0.9 and transitions >= 2)


def _estimate_frequency(values: torch.Tensor) -> float:
    primary = values[:, 0] - values[:, 0].mean()
    spectrum = torch.fft.rfft(primary)
    if spectrum.shape[0] <= 2:
        return 1.0
    index = int(torch.argmax(torch.abs(spectrum[1:])).item() + 1)
    return float(index / max(1.0, values.shape[0] - 1))


def _estimate_phase(values: torch.Tensor) -> float:
    if values.numel() == 0:
        return 0.0
    idx = int(torch.argmax(torch.abs(values)).item())
    return float(2.0 * math.pi * idx / max(1, values.shape[0]))


def _to_np(value: Any, *, shape: tuple[int, ...]) -> torch.Tensor:
    array = torch.as_tensor(value, dtype=torch.float32)
    if array.shape[0] < shape[0]:
        raise ValueError(f"Expected at least {shape[0]} frames, got {array.shape[0]}.")
    if len(shape) == 2 and array.ndim == 1:
        array = array.view(-1, 1)
    if len(shape) == 2 and array.shape[1] < shape[1]:
        raise ValueError(f"Expected {shape[1]} channels, got {array.shape[1]}.")
    return array[: shape[0], ...]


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
