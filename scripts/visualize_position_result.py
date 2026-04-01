#!/usr/bin/env python3
"""Visualize generated position trajectories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._trajectory_io import load_trajectory_tensor


def visualize_position_trajectories(pt_path: str, output_dir: str) -> None:
    trajectories, prompts = load_trajectory_tensor(pt_path, dimension="position", channels=3)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for index, trajectory in enumerate(trajectories):
        xyz = trajectory.numpy()
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        prompt = prompts[index] if index < len(prompts) else f"sample_{index}"
        frames = np.arange(xyz.shape[0])

        fig = plt.figure(figsize=(18, 5))

        ax1 = fig.add_subplot(131, projection="3d")
        ax1.plot(x, y, z, "b-", linewidth=2, alpha=0.8)
        ax1.scatter(x[0], y[0], z[0], c="green", s=80, marker="o", label="start")
        ax1.scatter(x[-1], y[-1], z[-1], c="red", s=80, marker="s", label="end")
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_zlabel("z")
        ax1.set_title(f"Position 3D Trajectory: {prompt}")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = fig.add_subplot(132)
        ax2.plot(x, y, "b-", linewidth=2, alpha=0.8)
        ax2.scatter(x[0], y[0], c="green", s=80, marker="o", label="start")
        ax2.scatter(x[-1], y[-1], c="red", s=80, marker="s", label="end")
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_title("Position XY Projection")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        ax3 = fig.add_subplot(133)
        ax3.plot(frames, x, "r-", label="x", linewidth=2)
        ax3.plot(frames, y, "g-", label="y", linewidth=2)
        ax3.plot(frames, z, "b-", label="z", linewidth=2)
        ax3.set_xlabel("Frame")
        ax3.set_ylabel("Value")
        ax3.set_title("Position vs Time")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_prompt = "".join(char if char.isalnum() or char in (" ", "_") else "_" for char in prompt)
        save_path = out_dir / f"position_{index}_{safe_prompt}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved position visualization: {save_path}")
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize position trajectories from a .pt file.")
    parser.add_argument(
        "--pt-path",
        type=str,
        default="outputs/position/position_result.pt",
        help="Path to a generated position trajectory .pt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/position",
        help="Directory to save visualization images.",
    )
    args = parser.parse_args()

    pt_path = Path(args.pt_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"PT file not found: {pt_path}")

    visualize_position_trajectories(str(pt_path), str(Path(args.output_dir)))


if __name__ == "__main__":
    main()
