# src/datasets/motion_dataset.py - Motion Trajectory Dataset for Training
"""
Motion trajectory dataset for DiT model training.
Handles per-layer JSON keyframes and text prompts.
"""

import json
import os

import pandas as pd
import torch
from torch.utils.data import Dataset
from src.datasets.prompt_csv import normalize_prompt_csv, write_prompt_csv
from src.utils.normalization import TrajectoryNormalizer


def remove_indices(lst, indices):
    indices = sorted(indices, reverse=True)
    for index in indices:
        if 0 <= index < len(lst):
            del lst[index]


class MotionTrajectoryDataset(Dataset):
    def __init__(
        self,
        json_dir,
        prompt_csv_list,
        save_dir,
        valid_idx=None,
    ):
        """
        Initialize dataset.

        Args:
            json_dir: Directory with per-layer JSON keyframes
            prompt_csv_list: List of prompt CSV files or single path
            save_dir: Directory to save preprocessed tensors
            valid_idx: Valid trajectory dimensions to use
        """
        self.valid_idx = valid_idx
        self.json_dir = json_dir
        self.json_list = []  # Will be auto-populated in preprocess_file2data

        if isinstance(prompt_csv_list, list):
            self.prompt_csv_list = prompt_csv_list
        else:
            self.prompt_csv_list = [prompt_csv_list]

        self.save_dir = save_dir
        self.save_dynamic = os.path.join(self.save_dir, "dynamic")
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.save_dynamic, exist_ok=True)

        self.traj_label_file = "traj_label.pt"
        self.traj_tensor_filename = {
            "all": "traj_label.pt",
            "des": "traj_label_des.pt",
        }
        self.prompt_filename = {
            "all": "prompts.csv",
            "des": "prompts_des.csv",
        }
        self.img_prompt_filename = self.prompt_filename  # Alias
        self.traj_path = None
        self.i_p_path = None

        self.prompts = []
        self.traj_label = torch.rand((1, 1, 1))
        self.static_idx = {"all": [], "des": []}

        # Normalization utility
        self.normalizer = TrajectoryNormalizer(self.save_dir)

    # -------------------------
    # preprocess_file2data: Build tensor from per-layer JSON
    # -------------------------
    def preprocess_file2data(self):
        """
        Process per-layer JSON keyframes into trajectory tensors.
        Expects JSON files to be named after images (e.g., A_xxx_0.json)
        and CSV to have img_name and prompt columns.
        """
        imgs_list = []
        prompts_list = []
        traj_label_list = []
        idx = 0

        # Load prompt mapping from CSV
        prompt_map = {}
        for csv_path in self.prompt_csv_list:
            df = pd.read_csv(csv_path, dtype=str, keep_default_na=False).fillna("")
            # Assume first column is img_name, second is prompt
            for _, row in df.iterrows():
                if len(row) >= 2:
                    img_name = str(row[0]).strip()
                    prompt = str(row[1]).strip()
                    if img_name and prompt and prompt != "跳过":
                        prompt_map[os.path.basename(img_name)] = prompt

        print(f"Loaded {len(prompt_map)} prompts from CSV")

        # auto detect json_list if empty
        if not self.json_list:
            if os.path.isdir(self.json_dir):
                self.json_list = [
                    f for f in os.listdir(self.json_dir) if f.endswith(".json")
                ]
                self.json_list.sort()

        print(f"Processing {len(self.json_list)} JSON files...")

        for json_name in self.json_list:
            json_path = os.path.join(self.json_dir, json_name)
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"Failed to read {json_name}: {e}")
                continue

            # For per-layer JSON, there should be only one sprite layer
            layers = data.get("layers", [])
            if not layers:
                continue

            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                if layer.get("type") != "sprite":
                    continue

                # Get image name from layer
                img_field = layer.get("img", "")
                if not img_field:
                    continue

                img_basename = os.path.basename(img_field)

                # Get prompt from CSV mapping
                prompt = prompt_map.get(img_basename, "")
                if not prompt or prompt == "跳过":
                    continue

                # Extract trajectory data
                img_layer_data = layer.get("data", {})
                position = torch.tensor(
                    img_layer_data.get("position", []), dtype=torch.float32
                )
                size = torch.tensor(img_layer_data.get("size", []), dtype=torch.float32)
                rotation = torch.tensor(
                    img_layer_data.get("rotation", []), dtype=torch.float32
                )
                opacity_vals = img_layer_data.get("opacity", None)

                if opacity_vals is None:
                    opacity = torch.ones((position.shape[0], 1), dtype=torch.float32)
                else:
                    opacity = torch.tensor(opacity_vals, dtype=torch.float32).unsqueeze(
                        1
                    )

                # concat (position/size/rotation/opacity)
                try:
                    traj_label = torch.cat((position, size, rotation, opacity), dim=1)
                except Exception as e:
                    print(f"Failed to concat tensors for {img_basename}: {e}")
                    continue

                if traj_label.shape[0] < 60:
                    continue

                idx += 1
                imgs_list.append(img_basename)
                prompts_list.append(prompt)
                traj_label_list.append(traj_label[:60])

                if idx % 1000 == 0:
                    print(f"Processed {idx} samples...")

        print(f"✓ Processed {idx} valid samples")

        assert len(imgs_list) == len(prompts_list) == len(traj_label_list), (
            "Data length mismatch"
        )

        # Compute statistics
        self.normalizer.compute_and_save_stats(
            torch.stack(traj_label_list), self.save_dir
        )

        # Save tensor file
        all_traj_label = torch.stack(traj_label_list, dim=0)
        torch.save(all_traj_label, os.path.join(self.save_dir, self.traj_label_file))
        print(
            f"Saved trajectory tensor to {os.path.join(self.save_dir, self.traj_label_file)}"
        )

        # write csv (img_name, prompt) with a stable English header
        out_csv = os.path.join(self.save_dir, self.prompt_filename["all"])
        write_prompt_csv(out_csv, zip(imgs_list, prompts_list))
        print(f"Saved prompt CSV to {out_csv}")

        return imgs_list, prompts_list, traj_label_list

    # -------------------------
    # split_data - only keep samples with valid descriptions
    # -------------------------
    def split_data(self):
        """
        Split data into samples with valid descriptions.
        Filters out empty prompts or placeholders like "跳过", "none", "null".
        Only creates 'des' (description) files - 'nodes' is no longer supported.
        """
        traj_label = torch.load(
            os.path.join(self.save_dir, self.traj_tensor_filename["all"])
        )
        traj_list_des = []
        rows_des = []

        prompt_csv_path = os.path.join(self.save_dir, self.prompt_filename["all"])
        rows = normalize_prompt_csv(prompt_csv_path)
        if len(rows) != len(traj_label):
            raise ValueError(
                "Mismatch between trajectory count and prompt count during split_data: "
                f"traj={len(traj_label)}, prompts={len(rows)}"
            )
        for traj, row in zip(traj_label, rows):
            desc = row[1].strip()
            # Only keep samples with valid descriptions
            if desc and desc.lower() not in ["跳过", "none", "null"]:
                traj_list_des.append(traj)
                rows_des.append((row[0], desc))

        # Save des files
        if traj_list_des:
            torch.save(
                torch.stack(traj_list_des, dim=0),
                os.path.join(self.save_dir, self.traj_tensor_filename["des"]),
            )

        write_prompt_csv(
            os.path.join(self.save_dir, self.img_prompt_filename["des"]),
            rows_des,
        )

        print(f"Valid description samples: {len(rows_des)}")

    def judge_static(self, split="all", tol=1e-6):
        self.traj_path = self.traj_tensor_filename[split]
        traj_label_list = torch.load(os.path.join(self.save_dir, self.traj_path))
        b = len(traj_label_list)
        for i in range(b):
            sub_tensor = traj_label_list[i]
            var = sub_tensor.var(dim=0)
            if torch.all(var <= tol):
                self.static_idx[split].append(i)
        print(f"Static trajectory count: {len(self.static_idx[split])}")
        if self.static_idx[split]:
            # remove and save dynamic
            traj_list = list(traj_label_list)
            remove_indices(traj_list, self.static_idx[split])
            torch.save(
                torch.stack(traj_list, dim=0),
                os.path.join(self.save_dynamic, self.traj_tensor_filename[split]),
            )
            normalize_prompt_csv(os.path.join(self.save_dir, self.img_prompt_filename[split]))
            df = pd.read_csv(
                os.path.join(self.save_dir, self.img_prompt_filename[split]),
                encoding="utf-8",
            )
            df.drop(self.static_idx[split], inplace=True)
            df.to_csv(
                os.path.join(self.save_dynamic, self.img_prompt_filename[split]),
                index=False,
            )

    def diffusion_collate(self, batch):
        """Collate function for diffusion training (text-only)."""
        traj_batch = []
        prompts_batch = []
        for item in batch:
            traj_batch.append(item["past_traj"])
            prompts_batch.append(item["prompts"])
        batch_traj = torch.stack(traj_batch)
        return {
            "past_traj": batch_traj,
            "prompts": prompts_batch,
            "labels": batch_traj[:, 0, :],
        }

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        """Get single sample (trajectory and prompt only)."""
        prompt_context = self.prompts[idx]
        trajectory = self.traj_label[idx]

        # Pad to 10 dimensions if needed
        if trajectory.shape[1] < 10:
            pad_size = 10 - trajectory.shape[1]
            pad = torch.zeros((trajectory.shape[0], pad_size))
            trajectory = torch.cat([trajectory, pad], dim=1)

        # Select valid dimensions
        if self.valid_idx is not None:
            trajectory = trajectory[:, self.valid_idx]

        return {
            "past_traj": trajectory,
            "prompts": prompt_context,
            "labels": trajectory,
        }
