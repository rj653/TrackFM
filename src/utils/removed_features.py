"""Helpers for features removed from the project."""

from __future__ import annotations


TRAJECTORY_DIT_REMOVAL_MESSAGE = (
    "The legacy local trajectory DiT stack has been removed from this project. "
    "Use the current diffusers-based dimension training and inference commands instead."
)


def build_removed_trajectory_dit_message(feature: str) -> str:
    """Build a consistent removal message for old trajectory DiT features."""

    return f"{feature} is unavailable. {TRAJECTORY_DIT_REMOVAL_MESSAGE}"


def raise_removed_trajectory_dit(feature: str) -> None:
    """Raise a runtime error for removed trajectory DiT features."""

    raise RuntimeError(build_removed_trajectory_dit_message(feature))
