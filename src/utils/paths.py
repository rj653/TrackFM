from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any
import tomllib

_PROJECT_ROOT: Path | None = None
_PATH_CONFIG: Dict[str, Any] = {}
_SCALAR_TYPES = (str, int, float, bool)


def _load_project_root() -> Path:
    """Infer project root (mars repo) with optional env override.

    - If MARS_ROOT is set, use it.
    - Otherwise, go up from this file: src/utils/ -> src/ -> project root.
    """
    env_root = os.environ.get("MARS_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    # This file is expected at <root>/src/utils/paths.py
    return Path(__file__).resolve().parents[2]


def _load_path_config() -> Dict[str, Any]:
    """Load optional static path config from TOML."""

    root = get_project_root()
    toml_path = root / "configs" / "paths.toml"
    if toml_path.exists():
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            flattened: Dict[str, Any] = {}
            for value in data.values():
                if isinstance(value, dict):
                    flattened.update(
                        {key: item for key, item in value.items() if isinstance(item, _SCALAR_TYPES)}
                    )
            if flattened:
                return flattened
    return {}


def get_project_root() -> Path:
    global _PROJECT_ROOT
    if _PROJECT_ROOT is None:
        _PROJECT_ROOT = _load_project_root()
    return _PROJECT_ROOT


def project_path(*parts: str) -> Path:
    """Build a path relative to the project root."""
    return get_project_root().joinpath(*parts)


def get_path(key: str, default_relative: str) -> Path:
    """Resolve a logical path with config and env overrides.

    Precedence:
    1. Explicit env var: MARS_<KEY_IN_UPPERCASE>
    2. configs/paths.toml
    3. <project_root>/<default_relative>

    - If an override is relative, it is interpreted relative to project root.
    - Returned path is always absolute.
    """
    global _PATH_CONFIG
    if not _PATH_CONFIG:
        _PATH_CONFIG = _load_path_config()

    root = get_project_root()

    # 1) Base default (project-root relative)
    path: Path = root / default_relative

    # 2) Config override
    cfg_val = _PATH_CONFIG.get(key)
    if isinstance(cfg_val, str) and cfg_val.strip():
        candidate = Path(cfg_val.strip())
        if not candidate.is_absolute():
            candidate = root / candidate
        path = candidate

    # 3) Env override (highest priority)
    env_key = f"MARS_{key.upper()}"
    env_val = os.environ.get(env_key)
    if env_val:
        candidate = Path(env_val).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        path = candidate

    return path.resolve()

def get_config_value(key: str, default: Any) -> Any:
    global _PATH_CONFIG
    if not _PATH_CONFIG:
        _PATH_CONFIG = _load_path_config()

    env_key = f"MARS_{key.upper()}"
    env_val = os.environ.get(env_key)
    if env_val is not None:
        return env_val
    return _PATH_CONFIG.get(key, default)


__all__ = ["get_project_root", "project_path", "get_path", "get_config_value"]
