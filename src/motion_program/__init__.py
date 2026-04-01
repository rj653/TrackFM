"""Motion Program v2: parameterized single-layer animation utilities."""

from .compiler import compile_keyframe_json_to_program
from .renderer import build_keyframe_json_from_program, render_program_to_fused_trajectory
from .schema import (
    CHANNEL_TO_ID,
    PRIMITIVE_TO_ID,
    BaseState,
    MotionEvent,
    MotionProgram,
    build_default_base_state,
)

__all__ = [
    "CHANNEL_TO_ID",
    "PRIMITIVE_TO_ID",
    "BaseState",
    "MotionEvent",
    "MotionProgram",
    "build_default_base_state",
    "build_keyframe_json_from_program",
    "compile_keyframe_json_to_program",
    "render_program_to_fused_trajectory",
]
