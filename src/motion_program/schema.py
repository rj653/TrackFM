"""Schema definitions for Motion Program v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FRAME_COUNT = 60
MAX_EVENT_SLOTS = 8
CHANNELS = ("position", "size", "rotation", "opacity")
PRIMITIVES = ("hold", "linear", "ease_in_out", "blink", "oscillate")
DEFAULT_POSITION0 = [0.0, 0.0, 0.0]
DEFAULT_SIZE0 = [1.0, 1.0, 1.0]
DEFAULT_ROTATION0 = [0.0, 0.0, 0.0]
DEFAULT_OPACITY0 = 1.0
DEFAULT_ANCHOR = [0.5, 0.5]
DEFAULT_IMAGE = "generated"
CHANNEL_TO_ID = {name: idx for idx, name in enumerate(CHANNELS)}
ID_TO_CHANNEL = {idx: name for name, idx in CHANNEL_TO_ID.items()}
PRIMITIVE_TO_ID = {name: idx for idx, name in enumerate(PRIMITIVES)}
ID_TO_PRIMITIVE = {idx: name for name, idx in PRIMITIVE_TO_ID.items()}


@dataclass
class BaseState:
    position0: list[float] = field(default_factory=lambda: list(DEFAULT_POSITION0))
    size0: list[float] = field(default_factory=lambda: list(DEFAULT_SIZE0))
    rotation0: list[float] = field(default_factory=lambda: list(DEFAULT_ROTATION0))
    opacity0: float = DEFAULT_OPACITY0
    anchor: list[float] = field(default_factory=lambda: list(DEFAULT_ANCHOR))
    img: str = DEFAULT_IMAGE

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BaseState":
        return cls(
            position0=_as_float_list(payload.get("position0"), [0.0, 0.0, 0.0]),
            size0=_as_float_list(payload.get("size0"), [1.0, 1.0, 1.0]),
            rotation0=_as_float_list(payload.get("rotation0"), [0.0, 0.0, 0.0]),
            opacity0=float(payload.get("opacity0", 1.0)),
            anchor=_as_float_list(payload.get("anchor"), [0.5, 0.5], length=2),
            img=str(payload.get("img") or "generated"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MotionEvent:
    active: bool
    channel: str
    primitive: str
    start_frame: int
    end_frame: int
    vec_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    vec_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    scalar_a: float = 0.0
    scalar_b: float = 0.0

    def __post_init__(self) -> None:
        self.channel = _normalize_channel(self.channel)
        self.primitive = _normalize_primitive(self.primitive)
        self.start_frame = max(0, min(FRAME_COUNT - 1, int(self.start_frame)))
        self.end_frame = max(self.start_frame, min(FRAME_COUNT - 1, int(self.end_frame)))
        self.vec_a = _as_float_list(self.vec_a, [0.0, 0.0, 0.0])
        self.vec_b = _as_float_list(self.vec_b, [0.0, 0.0, 0.0])
        self.scalar_a = float(self.scalar_a)
        self.scalar_b = float(self.scalar_b)
        self.active = bool(self.active)

    @classmethod
    def inactive(cls) -> "MotionEvent":
        return cls(
            active=False,
            channel="position",
            primitive="hold",
            start_frame=0,
            end_frame=0,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MotionEvent":
        return cls(
            active=bool(payload.get("active", True)),
            channel=str(payload.get("channel") or "position"),
            primitive=str(payload.get("primitive") or "hold"),
            start_frame=int(payload.get("start_frame", 0)),
            end_frame=int(payload.get("end_frame", 0)),
            vec_a=_as_float_list(payload.get("vec_a"), [0.0, 0.0, 0.0]),
            vec_b=_as_float_list(payload.get("vec_b"), [0.0, 0.0, 0.0]),
            scalar_a=float(payload.get("scalar_a", 0.0)),
            scalar_b=float(payload.get("scalar_b", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MotionProgram:
    version: str
    width: int
    height: int
    time: float
    frame_count: int
    name: str
    base_state: BaseState
    events: list[MotionEvent]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MotionProgram":
        return cls(
            version=str(payload.get("version") or "v2"),
            width=int(payload.get("width", 400)),
            height=int(payload.get("height", 400)),
            time=float(payload.get("time", 2.0)),
            frame_count=int(payload.get("frame_count", FRAME_COUNT)),
            name=str(payload.get("name") or "animation"),
            base_state=BaseState.from_dict(dict(payload.get("base_state") or {})),
            events=[
                MotionEvent.from_dict(item)
                for item in list(payload.get("events") or [])
            ][:MAX_EVENT_SLOTS],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "width": self.width,
            "height": self.height,
            "time": self.time,
            "frame_count": self.frame_count,
            "name": self.name,
            "base_state": self.base_state.to_dict(),
            "events": [event.to_dict() for event in self.events],
        }

    def sorted_events(self) -> list[MotionEvent]:
        return sorted(
            [event for event in self.events if event.active],
            key=lambda event: (
                CHANNEL_TO_ID[event.channel],
                event.start_frame,
                PRIMITIVE_TO_ID[event.primitive],
            ),
        )


def build_default_base_state(*, image_path: str | None = None) -> BaseState:
    """Return the explicit default base state used by Motion Program v2 inference."""

    return BaseState(
        position0=list(DEFAULT_POSITION0),
        size0=list(DEFAULT_SIZE0),
        rotation0=list(DEFAULT_ROTATION0),
        opacity0=DEFAULT_OPACITY0,
        anchor=list(DEFAULT_ANCHOR),
        img=image_path or DEFAULT_IMAGE,
    )


def _normalize_channel(channel: str) -> str:
    if channel not in CHANNEL_TO_ID:
        raise ValueError(f"Unsupported motion channel: {channel}")
    return channel


def _normalize_primitive(primitive: str) -> str:
    if primitive not in PRIMITIVE_TO_ID:
        raise ValueError(f"Unsupported motion primitive: {primitive}")
    return primitive


def _as_float_list(value: Any, default: list[float], *, length: int = 3) -> list[float]:
    if isinstance(value, (list, tuple)):
        items = [float(item) for item in list(value)[:length]]
        if len(items) < length:
            items.extend(default[len(items) : length])
        return items
    items = list(default[:length])
    if len(items) < length:
        items.extend([0.0] * (length - len(items)))
    return items
