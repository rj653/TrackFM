from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from huggingface_hub import snapshot_download

from src.utils.paths import get_config_value

logger = logging.getLogger(__name__)


def load_pretrained_once(
    loader: Callable[..., Any],
    name_or_path: str | Path,
    *,
    local_files_only: bool | None = None,
    **kwargs,
):
    """Load a Hugging Face model/tokenizer/pipeline from local cache if present.

    Behavior:
    - local path: load directly
    - remote repo id with cached snapshot: load from cache only
    - remote repo id without cache:
      - if ``local_files_only`` is True, raise
      - otherwise download once, then load from the downloaded snapshot
    """

    resolved = resolve_pretrained_source(name_or_path, local_files_only=local_files_only)
    load_kwargs = dict(kwargs)
    load_kwargs["local_files_only"] = True
    return loader(resolved, **load_kwargs)


def resolve_pretrained_source(
    name_or_path: str | Path,
    *,
    local_files_only: bool | None = None,
) -> str:
    candidate = Path(str(name_or_path))
    if candidate.exists():
        return str(candidate.resolve())

    cache_dir = _resolve_cache_dir()
    try:
        resolved = snapshot_download(
            repo_id=str(name_or_path),
            local_files_only=True,
            cache_dir=cache_dir,
        )
        logger.info("Loading Hugging Face model from local cache: %s", name_or_path)
        return resolved
    except Exception:
        if local_files_only:
            raise
        logger.info("Downloading Hugging Face model: %s", name_or_path)
        return snapshot_download(
            repo_id=str(name_or_path),
            local_files_only=False,
            cache_dir=cache_dir,
        )


def _resolve_cache_dir() -> str | None:
    value = str(get_config_value("huggingface_cache_dir", "")).strip()
    return value or None


__all__ = ["load_pretrained_once", "resolve_pretrained_source"]
