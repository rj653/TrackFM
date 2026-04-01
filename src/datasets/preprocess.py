"""
Dataset preprocessing utilities for converting raw keyframes to training format.
"""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.datasets.motion_dataset import MotionTrajectoryDataset

logger = logging.getLogger(__name__)


def extract_per_layer_keyframes(
    raw_keyframes_dir: str,
    output_dir: str,
    img_prompt_csv: str,
    clear_existing: bool = False,
) -> List[Tuple[str, str, str]]:
    """
    Extract per-layer keyframes from multi-layer JSON files.

    Args:
        raw_keyframes_dir: Directory with original multi-layer JSON files
        output_dir: Directory to save per-layer JSON files
        img_prompt_csv: CSV file with img_name and prompt columns
        clear_existing: Whether to clear output_dir if it exists

    Returns:
        List of (json_filename, img_basename, prompt) tuples
    """
    logger.info(f"Extracting per-layer keyframes from {raw_keyframes_dir}")

    # Load image-prompt mapping
    img_prompt_map = _load_img_prompt_mapping(img_prompt_csv)
    logger.info(f"Loaded {len(img_prompt_map)} image-prompt pairs")

    # Create output directory
    output_path = Path(output_dir)
    if clear_existing and output_path.exists():
        logger.warning(f"Clearing existing directory: {output_dir}")
        shutil.rmtree(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Process each JSON file
    records = []
    json_files = sorted(
        [f for f in os.listdir(raw_keyframes_dir) if f.endswith(".json")]
    )

    for fname in json_files:
        fpath = os.path.join(raw_keyframes_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read {fpath}: {e}")
            continue

        # Extract layers from different possible structures
        layers = _extract_layers(data)
        if not layers:
            continue

        # Process each layer
        for layer in layers:
            if not isinstance(layer, dict):
                continue

            # Find image reference in layer
            img_field = _find_img_field(layer)
            if not img_field:
                continue

            img_basename = os.path.basename(img_field)

            # Check if this layer has a prompt
            if img_basename not in img_prompt_map:
                continue

            # Create per-layer JSON
            new_json = _create_single_layer_json(data, layer)
            new_fname = os.path.splitext(img_basename)[0] + ".json"
            new_fpath = os.path.join(output_dir, new_fname)

            try:
                with open(new_fpath, "w", encoding="utf-8") as f:
                    json.dump(new_json, f, ensure_ascii=False, indent=2)
                records.append((new_fname, img_basename, img_prompt_map[img_basename]))
            except Exception as e:
                logger.warning(f"Failed to write {new_fpath}: {e}")
                continue

    logger.info(f"Extracted {len(records)} per-layer keyframes to {output_dir}")
    return records


def create_prepped_prompt_csv(records: List[Tuple[str, str, str]], output_csv: str):
    """
    Create prompt CSV file for preprocessed data.

    Args:
        records: List of (json_filename, img_basename, prompt) tuples
        output_csv: Output CSV file path
    """
    df = pd.DataFrame(records, columns=["json_file", "img_name", "prompt"])
    df[["img_name", "prompt"]].to_csv(output_csv, index=False, encoding="utf-8")
    logger.info(f"Created prompt CSV with {len(records)} entries: {output_csv}")


def _load_img_prompt_mapping(csv_path: str) -> Dict[str, str]:
    """Load image-prompt mapping from CSV"""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False).fillna("")

    # Auto-detect columns
    img_col = None
    prompt_col = None

    for col in df.columns:
        col_lower = col.lower()
        if img_col is None and any(
            x in col_lower for x in ["img", "image", "name", "layer"]
        ):
            img_col = col
        if prompt_col is None and any(
            x in col_lower for x in ["prompt", "text", "描述"]
        ):
            prompt_col = col

    # Fallback to first two columns
    if img_col is None:
        img_col = df.columns[0]
    if prompt_col is None:
        if len(df.columns) >= 2:
            prompt_col = df.columns[1]
        else:
            raise ValueError(f"Cannot find prompt column in {csv_path}")

    # Build mapping
    mapping = {}
    for _, row in df.iterrows():
        img_name = str(row[img_col]).strip()
        prompt = str(row[prompt_col]).strip()

        # Skip empty or invalid entries
        if not img_name or not prompt or prompt == "跳过":
            continue

        img_basename = os.path.basename(img_name)
        mapping[img_basename] = prompt

    return mapping


def _extract_layers(data: dict) -> list:
    """Extract layers from JSON data structure"""
    # Try different possible structures
    if "layers" in data and isinstance(data["layers"], list):
        return data["layers"]

    if "compositions" in data and isinstance(data["compositions"], list):
        for comp in data["compositions"]:
            if "items" in comp and isinstance(comp["items"], list):
                return comp["items"]

    return []


def _find_img_field(layer: dict) -> str | None:
    """Find image reference in layer"""
    # Direct img field
    if "img" in layer and layer.get("img"):
        return layer["img"]

    # Nested in data or content
    for key in ["data", "content"]:
        if key in layer and isinstance(layer[key], dict):
            nested = layer[key]
            if "img" in nested and nested.get("img"):
                return nested["img"]

    return None


def _create_single_layer_json(original_data: dict, layer: dict) -> dict:
    """Create a new JSON with single layer"""
    new_json = {}

    # Copy metadata
    for key in ("width", "height", "time", "name", "duration"):
        if key in original_data:
            new_json[key] = original_data[key]

    # Add single layer
    new_json["layers"] = [layer]

    return new_json


def preprocess_dataset(
    raw_keyframes_dir: str,
    img_prompt_csv: str,
    output_keyframes_dir: str,
    output_prompt_csv: str,
    clear_existing: bool = False,
    build_tensors: bool = True,
    valid_idx: list = None,
) -> int:
    """
    Complete dataset preprocessing pipeline.

    Args:
        raw_keyframes_dir: Directory with original multi-layer JSON files
        img_prompt_csv: Original CSV with img_name and prompt
        output_keyframes_dir: Output directory for per-layer keyframes
        output_prompt_csv: Output CSV file path
        clear_existing: Whether to clear existing preprocessed data
        build_tensors: Whether to build tensor files for training (default: True)
        valid_idx: List of valid trajectory indices (default: [0,1,3,4,5,8,9])

    Returns:
        Number of successfully preprocessed samples
    """
    logger.info("=" * 60)
    logger.info("Dataset Preprocessing Pipeline")
    logger.info("=" * 60)

    # Validate input directories
    if not os.path.exists(raw_keyframes_dir):
        raise ValueError(f"Raw keyframes directory not found: {raw_keyframes_dir}")
    if not os.path.exists(img_prompt_csv):
        raise ValueError(f"Prompt CSV not found: {img_prompt_csv}")

    # Step 1: Extract per-layer keyframes
    logger.info("Step 1/4: Extracting per-layer keyframes...")
    records = extract_per_layer_keyframes(
        raw_keyframes_dir=raw_keyframes_dir,
        output_dir=output_keyframes_dir,
        img_prompt_csv=img_prompt_csv,
        clear_existing=clear_existing,
    )

    # Step 2: Create prompt CSV
    logger.info("Step 2/4: Creating preprocessed prompt CSV...")
    create_prepped_prompt_csv(records, output_prompt_csv)

    # Step 3 & 4: Build tensor files
    if build_tensors:
        logger.info("Step 3/4: Building training tensor files...")
        logger.info("This may take a few minutes for large datasets...")

        if valid_idx is None:
            valid_idx = [0, 1, 3, 4, 5, 8, 9]

        # Determine save_dir from output paths
        save_dir = str(Path(output_keyframes_dir).parent)

        # Create dataset instance
        dataset = MotionTrajectoryDataset(
            json_dir=output_keyframes_dir,
            prompt_csv_list=[output_prompt_csv],
            valid_idx=valid_idx,
            save_dir=save_dir,
        )

        # Build tensors from keyframes
        logger.info("  → Processing keyframe files to tensors...")
        dataset.preprocess_file2data()

        # Split data (des vs nodes)
        logger.info("  → Splitting data by prompts...")
        dataset.split_data()

        # Filter static trajectories
        logger.info("Step 4/4: Filtering static trajectories...")
        dataset.judge_static(split="des")

        logger.info(f"✓ Tensor files created at {dataset.save_dynamic}")
    else:
        logger.info("Skipping tensor building (build_tensors=False)")

    logger.info("=" * 60)
    logger.info(f"✅ Preprocessing complete: {len(records)} samples")
    logger.info("=" * 60)

    return len(records)
