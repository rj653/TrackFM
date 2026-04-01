#!/usr/bin/env python3
"""Visualize generated opacity trajectories."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._trajectory_io import load_trajectory_tensor


def visualize_opacity_trajectories(pt_path: str, output_dir: str) -> None:
    trajectories, prompts = load_trajectory_tensor(pt_path, dimension="opacity", channels=1)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for b, tensor in enumerate(trajectories):
        traj = tensor.numpy().squeeze(-1)
        T = tensor.shape[0]
        alpha = traj
        frames = np.arange(T)
        prompt = prompts[b] if b < len(prompts) else f"sample_{b}"

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(frames, alpha, "b-", linewidth=2)
        ax.set_xlabel("Frame")
        ax.set_ylabel("alpha (opacity)")
        ax.set_title(f"Opacity (alpha) vs Time: {prompt}")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_prompt = "".join(c if c.isalnum() or c in (" ", "_") else "_" for c in prompt)
        save_path = out_dir / f"opacity_{b}_{safe_prompt}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ 已保存透明度(opacity)可视化: {save_path}")
        plt.close()

    print(f"\n可视化完成！查看目录: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize opacity trajectories from a .pt file")
    parser.add_argument(
        "--pt-path",
        type=str,
        default="outputs/opacity/opacity_result.pt",
        help="Path to a generated opacity trajectory .pt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/opacity",
        help="Directory to save visualization images.",
    )

    args = parser.parse_args()

    pt_path = Path(args.pt_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"PT file not found: {pt_path}")

    visualize_opacity_trajectories(str(pt_path), str(Path(args.output_dir)))


if __name__ == "__main__":
    main()
