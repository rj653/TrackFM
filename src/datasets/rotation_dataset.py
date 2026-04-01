"""Rotation dimension dataset for per-dimension DiT training.

This dataset provides preprocessing and loading utilities for rotation
trajectories (single channel ``rz``).

Expected files in ``save_dir`` after preprocessing:

    traj_label_rotation.pt   # Tensor of shape (N, 60, 1)
    prompts_rotation.csv     # CSV rows: img_name,prompt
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


class RotationDataset(Dataset):
    """Dataset for rotation (rz) trajectories."""

    def __init__(self, json_dir: str, dimension_csv: str, save_dir: str) -> None:
        self.json_dir = json_dir
        self.dimension_csv = dimension_csv
        self.save_dir = save_dir

        self._traj: Optional[torch.Tensor] = None
        self._prompts: List[str] = []

    # ------------------------------------------------------------------
    # Preprocessing API
    # ------------------------------------------------------------------
    def _load_dimension_mapping(self) -> Dict[str, str]:
        """Load image -> rotation prompt mapping from the dimension CSV."""

        df = pd.read_csv(self.dimension_csv, dtype=str, keep_default_na=False).fillna("")
        if df.empty:
            return {}

        columns = list(df.columns)
        img_col = columns[0]

        rot_col: Optional[str] = None
        for col in columns:
            if "旋转" in str(col):
                rot_col = col
                break
        if rot_col is None and len(columns) >= 5:
            rot_col = columns[4]

        if rot_col is None:
            return {}

        mapping: Dict[str, str] = {}
        for _, row in df.iterrows():
            img_name = str(row[img_col]).strip()
            prompt = str(row[rot_col]).strip()
            if not img_name or not prompt or prompt == "跳过":
                continue
            img_basename = os.path.basename(img_name)
            mapping[img_basename] = prompt

        return mapping

    def preprocess_file2data(self) -> Tuple[List[str], List[str], List[torch.Tensor]]:
        """Preprocess JSON keyframes into rotation trajectories (rz)."""

        os.makedirs(self.save_dir, exist_ok=True)

        mapping = self._load_dimension_mapping()
        if not mapping:
            print(f"[RotationDataset] No rotation entries found in {self.dimension_csv}")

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
                print(f"[RotationDataset] Failed to read {fpath}: {e}")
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

                rot_prompt = mapping.get(img_basename)
                if not rot_prompt or rot_prompt == "跳过":
                    continue

                layer_data = layer.get("data", {})
                rot_vals = layer_data.get("rotation", [])
                if not rot_vals:
                    continue

                rot_tensor = torch.tensor(rot_vals, dtype=torch.float32)
                # Accept [T] or [T,1]
                if rot_tensor.ndim == 1:
                    rot_tensor = rot_tensor.view(-1, 1)
                if rot_tensor.ndim != 2 or rot_tensor.size(1) < 1:
                    continue
                if rot_tensor.size(0) < 60:
                    continue

                traj = rot_tensor[:60, :1]
                imgs.append(img_basename)
                prompts.append(rot_prompt)
                trajs.append(traj)
                count += 1

                if count % 500 == 0:
                    print(f"[RotationDataset] Processed {count} samples...")

        if not trajs:
            print("[RotationDataset] No valid rotation samples found.")
            return imgs, prompts, trajs

        print(f"[RotationDataset] ✓ Processed {count} valid rotation samples")

        all_traj = torch.stack(trajs, dim=0)  # (N, 60, 1)

        normalizer = TrajectoryNormalizer(self.save_dir)
        normalizer.compute_and_save_stats(all_traj, self.save_dir)

        traj_path = os.path.join(self.save_dir, "traj_label_rotation.pt")
        torch.save(all_traj, traj_path)

        csv_path = os.path.join(self.save_dir, "prompts_rotation.csv")
        write_prompt_csv(csv_path, zip(imgs, prompts))

        print(f"[RotationDataset] Saved trajectories to {traj_path}")
        print(f"[RotationDataset] Saved prompts CSV to {csv_path}")

        return imgs, prompts, trajs

    # ------------------------------------------------------------------
    # Runtime loading API
    # ------------------------------------------------------------------
    def load_data(self, embed_path: Optional[str] = None) -> None:  # noqa: ARG002
        """Load preprocessed trajectories and prompts from ``save_dir``."""

        traj_path = os.path.join(self.save_dir, "traj_label_rotation.pt")
        if not os.path.exists(traj_path):
            raise FileNotFoundError(
                f"Rotation trajectory tensor not found: {traj_path}. "
                "Please run the rotation preprocessing pipeline first.",
            )

        self._traj = torch.load(traj_path, map_location="cpu")

        csv_path = os.path.join(self.save_dir, "prompts_rotation.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Rotation prompts CSV not found: {csv_path}. "
                "Please run the rotation preprocessing pipeline first.",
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

    def __len__(self) -> int:  # type: ignore[override]
        if self._traj is None:
            return 0
        return self._traj.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, Any]:  # type: ignore[override]
        if self._traj is None or not self._prompts:
            raise RuntimeError("RotationDataset.load_data() must be called before use.")

        traj = self._traj[idx]
        prompt = self._prompts[idx]

        return {
            "past_traj": traj,
            "prompts": prompt,
            "labels": traj,
        }
