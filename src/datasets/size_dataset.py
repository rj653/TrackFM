"""Size dimension dataset for per-dimension DiT training.

This dataset provides both:
- A preprocessing entrypoint that converts per-layer keyframe JSONs +
  ``img_prompt_dimensions.csv`` into size trajectories of shape
  (N, 60, 3) (``sx, sy, sz``).
- A lightweight Dataset interface used by ``train_size.py`` to load the
  preprocessed tensors and prompts.

Expected files in ``save_dir`` after preprocessing:

    traj_label_size.pt   # Tensor of shape (N, 60, 3)
    prompts_size.csv     # CSV rows: img_name,prompt
    mean.pt / std.pt / max.pt / min.pt  # normalization stats
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.datasets.prompt_csv import normalize_prompt_csv, write_prompt_csv
from src.utils.normalization import TrajectoryNormalizer


class SizeDataset(Dataset):
    """Dataset for size (sx, sy, sz) trajectories."""

    def __init__(self, json_dir: str, dimension_csv: str, save_dir: str) -> None:
        self.json_dir = json_dir
        self.dimension_csv = dimension_csv
        self.save_dir = save_dir

        self._traj: Optional[torch.Tensor] = None
        self._prompts: List[str] = []

    # ------------------------------------------------------------------
    # Preprocessing API (used by CLI and trainers)
    # ------------------------------------------------------------------
    def _load_dimension_mapping(self) -> Dict[str, str]:
        """Load image -> size prompt mapping from the dimension CSV.

        CSV header is typically: 编号, 原始描述, 位置, 大小, 旋转, 透明度.
        We use the first column as image id and the "大小" column (or
        index-3 fallback) as the size description.
        """

        df = pd.read_csv(self.dimension_csv, dtype=str, keep_default_na=False).fillna("")
        if df.empty:
            return {}

        columns = list(df.columns)
        img_col = columns[0]

        size_col: Optional[str] = None
        for col in columns:
            if "大小" in str(col):
                size_col = col
                break
        if size_col is None and len(columns) >= 4:
            size_col = columns[3]

        if size_col is None:
            return {}

        mapping: Dict[str, str] = {}
        for _, row in df.iterrows():
            img_name = str(row[img_col]).strip()
            prompt = str(row[size_col]).strip()
            if not img_name or not prompt or prompt == "跳过":
                continue
            img_basename = os.path.basename(img_name)
            mapping[img_basename] = prompt

        return mapping

    def preprocess_file2data(self) -> Tuple[List[str], List[str], List[torch.Tensor]]:
        """Preprocess JSON keyframes into size trajectories (sx, sy, sz)."""

        os.makedirs(self.save_dir, exist_ok=True)

        mapping = self._load_dimension_mapping()
        if not mapping:
            print(f"[SizeDataset] No size entries found in {self.dimension_csv}")

        json_files = [
            f for f in os.listdir(self.json_dir) if f.endswith(".json")
        ] if os.path.isdir(self.json_dir) else []
        json_files.sort()

        imgs: List[str] = []
        prompts: List[str] = []
        trajs: List[torch.Tensor] = []

        count = 0
        for fname in json_files:
            fpath = os.path.join(self.json_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[SizeDataset] Failed to read {fpath}: {e}")
                continue

            layers = data.get("layers", [])
            if not layers:
                continue

            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                if layer.get("type") != "sprite":
                    continue

                img_field = layer.get("img") or ""
                if not img_field:
                    continue
                img_basename = os.path.basename(img_field)

                size_prompt = mapping.get(img_basename)
                if not size_prompt or size_prompt == "跳过":
                    continue

                layer_data = layer.get("data", {})
                size_vals = layer_data.get("size", [])
                if not size_vals:
                    continue

                size_tensor = torch.tensor(size_vals, dtype=torch.float32)
                if size_tensor.ndim != 2 or size_tensor.size(1) < 3:
                    continue
                if size_tensor.size(0) < 60:
                    continue

                traj = size_tensor[:60, :3]
                imgs.append(img_basename)
                prompts.append(size_prompt)
                trajs.append(traj)
                count += 1

                if count % 500 == 0:
                    print(f"[SizeDataset] Processed {count} samples...")

        if not trajs:
            print("[SizeDataset] No valid size samples found.")
            return imgs, prompts, trajs

        print(f"[SizeDataset] ✓ Processed {count} valid size samples")

        all_traj = torch.stack(trajs, dim=0)  # (N, 60, 3)

        normalizer = TrajectoryNormalizer(self.save_dir)
        normalizer.compute_and_save_stats(all_traj, self.save_dir)

        traj_path = os.path.join(self.save_dir, "traj_label_size.pt")
        torch.save(all_traj, traj_path)

        csv_path = os.path.join(self.save_dir, "prompts_size.csv")
        write_prompt_csv(csv_path, zip(imgs, prompts))

        print(f"[SizeDataset] Saved trajectories to {traj_path}")
        print(f"[SizeDataset] Saved prompts CSV to {csv_path}")

        return imgs, prompts, trajs

    # ------------------------------------------------------------------
    # Public API expected by train_size.py
    # ------------------------------------------------------------------
    def load_data(self, embed_path: Optional[str] = None) -> None:  # noqa: ARG002
        """Load preprocessed trajectories and prompts from ``save_dir``."""

        traj_path = os.path.join(self.save_dir, "traj_label_size.pt")
        if not os.path.exists(traj_path):
            raise FileNotFoundError(
                f"Size trajectory tensor not found: {traj_path}. "
                "Please run the size preprocessing pipeline first.",
            )

        self._traj = torch.load(traj_path, map_location="cpu")

        csv_path = os.path.join(self.save_dir, "prompts_size.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Size prompts CSV not found: {csv_path}. "
                "Please run the size preprocessing pipeline first.",
            )

        rows = normalize_prompt_csv(csv_path)
        self._prompts = [prompt for _, prompt in rows]

        if self._traj.shape[0] != len(self._prompts):
            raise ValueError(
                "Mismatch between trajectory count and prompt count: "
                f"traj={self._traj.shape[0]}, prompts={len(self._prompts)}",
            )

    def diffusion_collate(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate function for diffusion training."""

        traj_batch = [item["past_traj"] for item in batch]
        prompts_batch = [item["prompts"] for item in batch]
        batch_traj = torch.stack(traj_batch)
        return {
            "past_traj": batch_traj,
            "prompts": prompts_batch,
            "labels": batch_traj,
        }

    # ------------------------------------------------------------------
    # Standard Dataset interface
    # ------------------------------------------------------------------
    def __len__(self) -> int:  # type: ignore[override]
        if self._traj is None:
            return 0
        return self._traj.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, Any]:  # type: ignore[override]
        if self._traj is None or not self._prompts:
            raise RuntimeError("SizeDataset.load_data() must be called before use.")

        traj = self._traj[idx]
        prompt = self._prompts[idx]

        return {
            "past_traj": traj,
            "prompts": prompt,
            "labels": traj,
        }
