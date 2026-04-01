"""Dataset and preprocessing helpers for Motion Program v2."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.datasets.prompt_csv import normalize_prompt_csv, write_prompt_csv

from .compiler import compile_keyframe_json_to_program
from .schema import CHANNEL_TO_ID, FRAME_COUNT, MAX_EVENT_SLOTS, PRIMITIVE_TO_ID, MotionEvent, MotionProgram

logger = logging.getLogger(__name__)


class MotionProgramDataset(Dataset):
    """Load fixed-slot Motion Program targets."""

    def __init__(self, data_dir: str) -> None:
        self.data_dir = data_dir
        self._targets: dict[str, torch.Tensor] | None = None
        self._prompts: list[str] = []

    def load_data(self) -> None:
        target_path = os.path.join(self.data_dir, "motion_program_targets.pt")
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Motion program targets not found: {target_path}")
        self._targets = torch.load(target_path, map_location="cpu")

        csv_path = os.path.join(self.data_dir, "prompts_motion_program.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Prompt CSV not found: {csv_path}")
        rows = normalize_prompt_csv(csv_path)
        self._prompts = [prompt for _, prompt in rows]
        if len(self._prompts) != self._targets["active"].shape[0]:
            raise ValueError("Mismatch between prompt count and motion program target count.")

    def __len__(self) -> int:  # type: ignore[override]
        if self._targets is None:
            return 0
        return self._targets["active"].shape[0]

    def __getitem__(self, idx: int) -> dict[str, Any]:  # type: ignore[override]
        if self._targets is None:
            raise RuntimeError("MotionProgramDataset.load_data() must be called before use.")
        return {
            "prompt": self._prompts[idx],
            "active": self._targets["active"][idx],
            "channel": self._targets["channel"][idx],
            "primitive": self._targets["primitive"][idx],
            "time": self._targets["time"][idx],
            "vec_a": self._targets["vec_a"][idx],
            "vec_b": self._targets["vec_b"][idx],
            "scalars": self._targets["scalars"][idx],
        }

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "prompts": [item["prompt"] for item in batch],
            "active": torch.stack([item["active"] for item in batch], dim=0),
            "channel": torch.stack([item["channel"] for item in batch], dim=0),
            "primitive": torch.stack([item["primitive"] for item in batch], dim=0),
            "time": torch.stack([item["time"] for item in batch], dim=0),
            "vec_a": torch.stack([item["vec_a"] for item in batch], dim=0),
            "vec_b": torch.stack([item["vec_b"] for item in batch], dim=0),
            "scalars": torch.stack([item["scalars"] for item in batch], dim=0),
        }


def preprocess_motion_program_dataset(
    *,
    json_dir: str,
    dimension_csv: str,
    save_dir: str,
) -> dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)
    program_dir = os.path.join(save_dir, "programs")
    os.makedirs(program_dir, exist_ok=True)
    for existing in Path(program_dir).glob("*.json"):
        existing.unlink()

    prompt_map = _load_prompt_mapping(dimension_csv)
    json_files = sorted(Path(json_dir).glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in: {json_dir}")

    prompts: list[tuple[str, str]] = []
    programs: list[MotionProgram] = []
    emitted_names: set[str] = set()
    summary = {
        "source_json_count": len(json_files),
        "source_sprite_layers": 0,
        "valid_programs": 0,
        "skipped_empty_files": 0,
        "skipped_bad_json": 0,
        "skipped_non_sprite_layers": 0,
        "skipped_missing_prompt": 0,
        "skipped_short_frames": 0,
        "skipped_compile_error": 0,
    }
    for json_path in json_files:
        if json_path.stat().st_size == 0:
            summary["skipped_empty_files"] += 1
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            summary["skipped_bad_json"] += 1
            logger.warning("Skipping invalid Motion Program source JSON %s: %s", json_path, exc)
            continue

        layers = list(payload.get("layers") or [])
        if not layers:
            summary["skipped_compile_error"] += 1
            logger.warning("Skipping Motion Program source JSON without layers: %s", json_path)
            continue

        for layer_idx, layer in enumerate(layers):
            if not isinstance(layer, dict) or layer.get("type") != "sprite":
                summary["skipped_non_sprite_layers"] += 1
                continue

            summary["source_sprite_layers"] += 1
            layer_img = _resolve_layer_image_name(layer)
            prompt = _resolve_prompt(prompt_map, layer_img)
            if not prompt:
                summary["skipped_missing_prompt"] += 1
                continue
            if not _layer_has_complete_frames(layer):
                summary["skipped_short_frames"] += 1
                continue

            single_layer_payload = _build_single_layer_payload(payload, layer, fallback_name=json_path.stem)
            try:
                program = compile_keyframe_json_to_program(single_layer_payload, image_path=layer_img)
            except Exception as exc:
                summary["skipped_compile_error"] += 1
                logger.warning(
                    "Skipping Motion Program compile failure for %s layer %s: %s",
                    json_path.name,
                    layer_idx,
                    exc,
                )
                continue

            output_name = _build_output_name(
                layer_img=layer_img,
                fallback_stem=json_path.stem,
                layer_idx=layer_idx,
                emitted_names=emitted_names,
            )
            emitted_names.add(output_name)
            programs.append(program)
            prompts.append((output_name, prompt))
            Path(program_dir, output_name).write_text(
                json.dumps(program.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            summary["valid_programs"] += 1

    if not programs:
        raise ValueError(
            "No valid Motion Program samples were produced during preprocessing. "
            "Check that the prompt CSV matches the raw layer image basenames."
        )

    targets = _vectorize_programs(programs)
    torch.save(targets, os.path.join(save_dir, "motion_program_targets.pt"))
    write_prompt_csv(os.path.join(save_dir, "prompts_motion_program.csv"), prompts)

    summary.update({
        "count": len(programs),
        "program_dir": program_dir,
        "targets_path": os.path.join(save_dir, "motion_program_targets.pt"),
        "prompts_path": os.path.join(save_dir, "prompts_motion_program.csv"),
    })
    Path(save_dir, "summary_motion_program.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _load_prompt_mapping(csv_path: str) -> dict[str, str]:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=None).fillna("")
    if df.empty:
        return {}
    if _looks_like_header_row([str(value).strip() for value in df.iloc[0].tolist()]):
        header = [str(value).strip() for value in df.iloc[0].tolist()]
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = header
    else:
        df.columns = [f"col_{idx}" for idx in range(df.shape[1])]

    columns = list(df.columns)
    image_col = columns[0]
    prompt_col = next((col for col in columns if "原始描述" in str(col)), None)
    if prompt_col is None:
        prompt_col = next(
            (col for col in columns if any(key in str(col).lower() for key in ("prompt", "text", "描述"))),
            None,
        )
    if prompt_col is None and len(columns) >= 2:
        prompt_col = columns[1]
    fallback_cols = [col for col in columns if any(key in str(col) for key in ("位置", "大小", "旋转", "透明度"))]
    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        image_name = str(row[image_col]).strip()
        if not image_name:
            continue
        prompt = str(row[prompt_col]).strip() if prompt_col else ""
        if not prompt:
            prompt = "，".join(
                text for text in (str(row[col]).strip() for col in fallback_cols)
                if text and text != "跳过"
            )
        if not prompt:
            continue
        basename = os.path.basename(image_name)
        stem = Path(basename).stem
        mapping[basename] = prompt
        mapping[stem] = prompt
    return mapping


def _looks_like_header_row(values: list[str]) -> bool:
    if not values:
        return False
    first = values[0].strip().lower()
    if any(token in first for token in ("img", "image", "name", "编号", "json")):
        return True
    joined = " ".join(values)
    return any(token in joined for token in ("原始描述", "位置", "大小", "旋转", "透明度", "prompt"))


def _resolve_prompt(prompt_map: dict[str, str], image_name: str | None) -> str | None:
    if not image_name:
        return None
    basename = os.path.basename(image_name)
    stem = Path(basename).stem
    return prompt_map.get(basename) or prompt_map.get(stem)


def _resolve_layer_image_name(layer: dict[str, Any]) -> str | None:
    image_name = layer.get("img")
    if image_name:
        return str(image_name)
    data = dict(layer.get("data") or {})
    image_name = data.get("img")
    if image_name:
        return str(image_name)
    return None


def _layer_has_complete_frames(layer: dict[str, Any]) -> bool:
    data = dict(layer.get("data") or {})
    return (
        len(list(data.get("position") or [])) >= FRAME_COUNT
        and len(list(data.get("size") or [])) >= FRAME_COUNT
        and len(list(data.get("rotation") or [])) >= FRAME_COUNT
        and len(list(data.get("opacity") or [])) >= FRAME_COUNT
    )


def _build_single_layer_payload(
    payload: dict[str, Any],
    layer: dict[str, Any],
    *,
    fallback_name: str,
) -> dict[str, Any]:
    single_layer = {
        key: payload[key]
        for key in ("width", "height", "time", "duration")
        if key in payload
    }
    image_name = _resolve_layer_image_name(layer)
    single_layer["name"] = str(payload.get("name") or Path(image_name or fallback_name).stem)
    single_layer["layers"] = [layer]
    return single_layer


def _build_output_name(
    *,
    layer_img: str | None,
    fallback_stem: str,
    layer_idx: int,
    emitted_names: set[str],
) -> str:
    preferred_stem = Path(os.path.basename(layer_img)).stem if layer_img else f"{fallback_stem}_{layer_idx}"
    candidate = f"{preferred_stem}.json"
    suffix = 1
    while candidate in emitted_names:
        candidate = f"{preferred_stem}_{suffix}.json"
        suffix += 1
    return candidate


def _vectorize_programs(programs: list[MotionProgram]) -> dict[str, torch.Tensor]:
    active = []
    channel = []
    primitive = []
    time = []
    vec_a = []
    vec_b = []
    scalars = []
    for program in programs:
        slots = program.sorted_events()
        if len(slots) < MAX_EVENT_SLOTS:
            slots = slots + [MotionEvent.inactive() for _ in range(MAX_EVENT_SLOTS - len(slots))]
        else:
            slots = slots[:MAX_EVENT_SLOTS]
        active.append(torch.tensor([1.0 if slot.active else 0.0 for slot in slots], dtype=torch.float32))
        channel.append(torch.tensor([CHANNEL_TO_ID[slot.channel] for slot in slots], dtype=torch.long))
        primitive.append(torch.tensor([PRIMITIVE_TO_ID[slot.primitive] for slot in slots], dtype=torch.long))
        time.append(
            torch.tensor(
                [[slot.start_frame / 59.0, slot.end_frame / 59.0] for slot in slots],
                dtype=torch.float32,
            )
        )
        vec_a.append(torch.tensor([slot.vec_a for slot in slots], dtype=torch.float32))
        vec_b.append(torch.tensor([slot.vec_b for slot in slots], dtype=torch.float32))
        scalars.append(torch.tensor([[slot.scalar_a, slot.scalar_b] for slot in slots], dtype=torch.float32))
    return {
        "active": torch.stack(active, dim=0),
        "channel": torch.stack(channel, dim=0),
        "primitive": torch.stack(primitive, dim=0),
        "time": torch.stack(time, dim=0),
        "vec_a": torch.stack(vec_a, dim=0),
        "vec_b": torch.stack(vec_b, dim=0),
        "scalars": torch.stack(scalars, dim=0),
    }
