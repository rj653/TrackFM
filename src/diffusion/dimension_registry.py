from __future__ import annotations

from pathlib import Path

from src.diffusion.dimension_specs import (
    OPACITY_SPEC,
    POSITION_SPEC,
    ROTATION_SPEC,
    SIZE_SPEC,
)
from src.utils.paths import get_path

DIMENSION_SPECS = {
    "position": POSITION_SPEC,
    "size": SIZE_SPEC,
    "rotation": ROTATION_SPEC,
    "opacity": OPACITY_SPEC,
}

DIMENSION_PATH_KEYS = {
    "position": {"checkpoint": "position_checkpoint", "data": "position_data"},
    "size": {"checkpoint": "size_checkpoint", "data": "size_data"},
    "rotation": {"checkpoint": "rotation_checkpoint", "data": "rotation_data"},
    "opacity": {"checkpoint": "opacity_checkpoint", "data": "opacity_data"},
}


def resolve_dimension_path(name: str, *, kind: str, root_dir: str, root_key: str) -> str:
    config_key = DIMENSION_PATH_KEYS[name][kind]
    configured_path = get_path(config_key, "")
    configured_root = get_path(root_key, "")
    requested_root = Path(root_dir).expanduser().resolve()
    if requested_root == configured_root:
        return str(configured_path)
    return str(requested_root / configured_path.name)


def resolve_dimension_paths(*, kind: str, root_dir: str, root_key: str) -> dict[str, str]:
    return {
        name: resolve_dimension_path(
            name,
            kind=kind,
            root_dir=root_dir,
            root_key=root_key,
        )
        for name in DIMENSION_PATH_KEYS
    }


__all__ = [
    "DIMENSION_PATH_KEYS",
    "DIMENSION_SPECS",
    "resolve_dimension_path",
    "resolve_dimension_paths",
]
