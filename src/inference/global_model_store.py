"""Compact bundle loader for four trajectory dimension models."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from diffusers import DDPMScheduler, FlowMatchEulerDiscreteScheduler, StableAudioDiTModel

from src.diffusion.pipeline import TrajectoryTextPipeline
from src.diffusion.scheduler_factory import create_inference_scheduler, normalize_training_mode
from src.diffusion.text_encoder import build_text_encoder
from src.utils.device import resolve_device, resolve_map_location
from src.utils.normalization import TrajectoryNormalizer

DIMENSION_NAMES = ("position", "size", "rotation", "opacity")
BUNDLE_FORMAT_VERSION = 2


class GlobalModelStore:
    """Store four dimension checkpoints as four `.pt` files in one directory."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)

    def path(self, name: str) -> Path:
        return self.root_dir / f"{name}.pt"

    def manifest_path(self) -> Path:
        return self.root_dir / "manifest.json"

    def exists(self, *, names=DIMENSION_NAMES) -> bool:
        names = _normalize_names(names)
        return self.manifest_path().exists() and all(self.path(name).exists() for name in names)

    def matches(self, *, checkpoints: dict[str, str], data_dirs: dict[str, str], names=DIMENSION_NAMES) -> bool:
        names = _normalize_names(names)
        if not self.exists(names=names):
            return False
        manifest = _load_manifest(self.manifest_path())
        if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
            return False
        manifest_dimensions = manifest.get("dimensions", {})
        expected_sources = {
            name: _build_manifest_entry(
                checkpoint_dir=Path(checkpoints[name]),
                data_dir=Path(data_dirs[name]),
            )
            for name in names
        }
        return all(manifest_dimensions.get(name) == expected_sources[name] for name in names)

    def build_from_paths(self, *, checkpoints: dict[str, str], data_dirs: dict[str, str], names=DIMENSION_NAMES) -> None:
        names = _normalize_names(names)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        manifest = _load_manifest(self.manifest_path())
        manifest["format_version"] = BUNDLE_FORMAT_VERSION
        manifest["dimensions"] = {
            name: entry
            for name, entry in manifest.get("dimensions", {}).items()
            if self.path(name).exists()
        }
        for name in names:
            checkpoint_dir = Path(checkpoints[name])
            data_dir = Path(data_dirs[name])
            source_checkpoint = str(checkpoint_dir)
            source_data_dir = str(data_dir)
            metadata = json.loads((checkpoint_dir / "model_metadata.json").read_text(encoding="utf-8"))
            transformer = StableAudioDiTModel.from_pretrained(checkpoint_dir / "transformer")
            scheduler = _load_training_scheduler(
                metadata["training_mode"],
                checkpoint_dir / "scheduler",
            )
            payload = {
                "source_checkpoint": source_checkpoint,
                "source_data_dir": source_data_dir,
                "metadata": _sanitize_bundle_value(metadata),
                "transformer_config": _sanitize_bundle_value(dict(transformer.config)),
                "transformer_state_dict": {
                    key: value.detach().cpu()
                    for key, value in transformer.state_dict().items()
                },
                "scheduler_config": _sanitize_bundle_value(dict(scheduler.config)),
                "normalization_stats": {
                    "mean": torch.load(data_dir / "mean.pt", map_location="cpu"),
                    "std": torch.load(data_dir / "std.pt", map_location="cpu"),
                    "max": torch.load(data_dir / "max.pt", map_location="cpu"),
                    "min": torch.load(data_dir / "min.pt", map_location="cpu"),
                },
            }
            torch.save(payload, self.path(name))
            manifest["dimensions"][name] = _build_manifest_entry(
                checkpoint_dir=checkpoint_dir,
                data_dir=data_dir,
            )
        self.manifest_path().write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_pipeline(
        self,
        name: str,
        *,
        device: str = "cuda",
        scheduler_name: str | None = None,
        map_location: str | torch.device | None = None,
    ) -> TrajectoryTextPipeline:
        if name not in DIMENSION_NAMES:
            raise ValueError(f"Unsupported dimension: {name}")
        device_obj = resolve_device(device)
        map_location_obj = resolve_map_location(map_location, device=device_obj)
        payload = torch.load(self.path(name), map_location=map_location_obj)
        metadata = dict(payload["metadata"])
        tokenizer, text_encoder, _ = build_text_encoder(
            metadata["text_encoder_name_or_path"],
            device=device_obj,
        )
        transformer = StableAudioDiTModel.from_config(payload["transformer_config"])
        transformer.load_state_dict(payload["transformer_state_dict"])
        training_mode = normalize_training_mode(metadata["training_mode"])
        base_scheduler = _build_scheduler_from_config(training_mode, payload["scheduler_config"])
        scheduler = create_inference_scheduler(
            training_mode,
            scheduler_name,
            config=base_scheduler.config,
        )
        normalizer = TrajectoryNormalizer(str(self.root_dir))
        normalizer.mean = payload["normalization_stats"]["mean"]
        normalizer.std = payload["normalization_stats"]["std"]
        normalizer.max_val = payload["normalization_stats"]["max"]
        normalizer.min_val = payload["normalization_stats"]["min"]
        return TrajectoryTextPipeline(
            transformer=transformer,
            scheduler=scheduler,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            metadata=metadata,
            normalizer=normalizer,
        ).to(device_obj)

    def load_pipelines(
        self,
        *,
        device: str = "cuda",
        scheduler_name: str | None = None,
        map_location: str | torch.device | None = None,
        names = DIMENSION_NAMES,
    ) -> dict[str, TrajectoryTextPipeline]:
        return {
            name: self.load_pipeline(
                name,
                device=device,
                scheduler_name=scheduler_name,
                map_location=map_location,
            )
            for name in names
        }


def _load_training_scheduler(training_mode: str, scheduler_dir: Path):
    if normalize_training_mode(training_mode) == "ddpm":
        return DDPMScheduler.from_pretrained(scheduler_dir)
    return FlowMatchEulerDiscreteScheduler.from_pretrained(scheduler_dir)


def _build_scheduler_from_config(training_mode: str, config: dict):
    if normalize_training_mode(training_mode) == "ddpm":
        return DDPMScheduler.from_config(config)
    return FlowMatchEulerDiscreteScheduler.from_config(config)


def _build_manifest_entry(*, checkpoint_dir: Path, data_dir: Path) -> dict:
    return {
        "source_checkpoint": str(checkpoint_dir),
        "source_data_dir": str(data_dir),
        "checkpoint_version": {
            "model_metadata": _mtime(checkpoint_dir / "model_metadata.json"),
            "training_state": _mtime(checkpoint_dir / "training_state.pt"),
            "transformer": _tree_mtime(checkpoint_dir / "transformer"),
            "scheduler": _tree_mtime(checkpoint_dir / "scheduler"),
        },
        "data_version": {
            name: _mtime(data_dir / f"{name}.pt")
            for name in ("mean", "std", "max", "min")
        },
    }


def _mtime(path: Path) -> int | None:
    if not path.exists():
        return None
    return int(path.stat().st_mtime_ns)


def _tree_mtime(path: Path) -> int | None:
    if not path.exists():
        return None
    latest = int(path.stat().st_mtime_ns)
    for child in path.rglob("*"):
        latest = max(latest, int(child.stat().st_mtime_ns))
    return latest


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"format_version": BUNDLE_FORMAT_VERSION, "dimensions": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_names(names) -> tuple[str, ...]:
    normalized = []
    for name in names:
        if name not in DIMENSION_NAMES:
            raise ValueError(f"Unsupported dimension: {name}")
        if name not in normalized:
            normalized.append(name)
    return tuple(normalized)


def _sanitize_bundle_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): _sanitize_bundle_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_bundle_value(item) for item in value]
    return value


__all__ = ["DIMENSION_NAMES", "GlobalModelStore"]
