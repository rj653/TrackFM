"""Position dimension dataset and preprocessing utilities.

This module provides a PositionDataset used for:
- Preprocessing per-layer keyframe JSONs + dimension CSV into
  trajectory tensors of shape (N, 60, 3) for (x, y, z).
- Loading the preprocessed tensors and prompts for training
  a per-dimension DiT diffusion model.

It is designed to be compatible with:
- src/trainers/train_position.py
- main.py: preprocess-position / train-position / infer-position

Expected files in ``save_dir`` after preprocessing:

    traj_label_position.pt   # Tensor of shape (N, 60, 3)
    prompts_position.csv     # CSV rows: img_name,prompt
    mean.pt / std.pt / max.pt / min.pt  # normalization stats (3 dims)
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


class PositionDataset(Dataset):
    """Dataset for position (x, y, z) trajectories.

    Parameters mirror the historical API used by older scripts:

    - ``json_dir``: directory containing per-layer JSON keyframes
    - ``dimension_csv``: CSV with columns like 编号, 原始描述, 位置, 大小, 旋转, 透明度
    - ``save_dir``: directory where preprocessed tensors and stats are stored

    At runtime (for training / inference), the dataset only reads from
    ``save_dir``; ``json_dir`` and ``dimension_csv`` are used during
    preprocessing via :meth:`preprocess_file2data`.
    """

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
        """Load image -> position prompt mapping from the dimension CSV.

        The CSV is expected to have at least two columns, where the
        first column is an image identifier (e.g. ``A_xxx_1.png``) and
        one of the columns corresponds to the position description.

        In the provided dataset, the header is:
            编号, 原始描述, 位置, 大小, 旋转, 透明度

        We treat the first column as ``img_id`` and the "位置" column
        (or its index-2 fallback) as the position prompt.
        """

        df = pd.read_csv(self.dimension_csv, dtype=str, keep_default_na=False).fillna("")
        if df.empty:
            return {}

        columns = list(df.columns)
        img_col = columns[0]

        # Try to find a column whose name contains "位置"; fallback to index 2
        pos_col: Optional[str] = None
        for col in columns:
            if "位置" in str(col):
                pos_col = col
                break
        if pos_col is None and len(columns) >= 3:
            pos_col = columns[2]

        if pos_col is None:
            # No suitable column, nothing to map
            return {}

        mapping: Dict[str, str] = {}
        for _, row in df.iterrows():
            img_name = str(row[img_col]).strip()
            prompt = str(row[pos_col]).strip()
            if not img_name or not prompt or prompt == "跳过":
                continue
            img_basename = os.path.basename(img_name)
            mapping[img_basename] = prompt

        return mapping

    def preprocess_file2data(self) -> Tuple[List[str], List[str], List[torch.Tensor]]:
        """Preprocess JSON keyframes into position trajectories.

        Reads all ``*.json`` files under ``json_dir``, extracts the
        sprite layer's ``data.position`` field (assumed shape [T, 3]),
        aligns them with the position column in ``dimension_csv``, and
        saves a stacked tensor plus prompts CSV and normalization stats
        under ``save_dir``.

        Returns:
            (imgs, prompts, trajs) where
                imgs:    list of image basenames
                prompts: list of position prompts
                trajs:   list of tensors (60, 3)
        """

        os.makedirs(self.save_dir, exist_ok=True)

        mapping = self._load_dimension_mapping()
        if not mapping:
            print(f"[PositionDataset] No position entries found in {self.dimension_csv}")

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
                print(f"[PositionDataset] Failed to read {fpath}: {e}")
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

                pos_prompt = mapping.get(img_basename)
                if not pos_prompt or pos_prompt == "跳过":
                    continue

                layer_data = layer.get("data", {})
                pos_vals = layer_data.get("position", [])
                if not pos_vals:
                    continue

                pos_tensor = torch.tensor(pos_vals, dtype=torch.float32)
                # Expect [T, 3]
                if pos_tensor.ndim != 2 or pos_tensor.size(1) < 3:
                    continue
                if pos_tensor.size(0) < 60:
                    # Not enough frames
                    continue

                traj = pos_tensor[:60, :3]
                imgs.append(img_basename)
                prompts.append(pos_prompt)
                trajs.append(traj)
                count += 1

                if count % 500 == 0:
                    print(f"[PositionDataset] Processed {count} samples...")

        if not trajs:
            print("[PositionDataset] No valid position samples found.")
            return imgs, prompts, trajs

        print(f"[PositionDataset] ✓ Processed {count} valid position samples")

        all_traj = torch.stack(trajs, dim=0)  # (N, 60, 3)

        # Compute and save normalization stats
        normalizer = TrajectoryNormalizer(self.save_dir)
        normalizer.compute_and_save_stats(all_traj, self.save_dir)

        # Save trajectory tensor
        traj_path = os.path.join(self.save_dir, "traj_label_position.pt")
        torch.save(all_traj, traj_path)

        # Save prompts CSV (img_name, prompt)
        csv_path = os.path.join(self.save_dir, "prompts_position.csv")
        write_prompt_csv(csv_path, zip(imgs, prompts))

        print(f"[PositionDataset] Saved trajectories to {traj_path}")
        print(f"[PositionDataset] Saved prompts CSV to {csv_path}")

        return imgs, prompts, trajs

    # ------------------------------------------------------------------
    # Runtime loading API (used by trainers/inference)
    # ------------------------------------------------------------------
    def load_data(self, embed_path: Optional[str] = None) -> None:  # noqa: ARG002
        """Load preprocessed trajectories and prompts from ``save_dir``.

        ``embed_path`` is accepted for API compatibility but ignored,
        since the current DiT models compute text embeddings on the fly.
        """

        traj_path = os.path.join(self.save_dir, "traj_label_position.pt")
        if not os.path.exists(traj_path):
            raise FileNotFoundError(
                f"Position trajectory tensor not found: {traj_path}. "
                "Please run the position preprocessing pipeline first.",
            )

        self._traj = torch.load(traj_path, map_location="cpu")

        csv_path = os.path.join(self.save_dir, "prompts_position.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Position prompts CSV not found: {csv_path}. "
                "Please run the position preprocessing pipeline first.",
            )

        rows = normalize_prompt_csv(csv_path)
        self._prompts = [prompt for _, prompt in rows]

        if self._traj.shape[0] != len(self._prompts):
            raise ValueError(
                "Mismatch between trajectory count and prompt count: "
                f"traj={self._traj.shape[0]}, prompts={len(self._prompts)}",
            )

    def diffusion_collate(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate function for diffusion training.

        Returns a dict with keys compatible with ``GaussianDiffusionTrainer``.
        """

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
            raise RuntimeError("PositionDataset.load_data() must be called before use.")

        traj = self._traj[idx]
        prompt = self._prompts[idx]

        return {
            "past_traj": traj,
            "prompts": prompt,
            "labels": traj,
        }
