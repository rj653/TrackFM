#!/usr/bin/env python3
"""Visualize generated size trajectories."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._trajectory_io import load_trajectory_tensor


def visualize_size_trajectories(pt_path: str, output_dir: str) -> None:
    trajectories, prompts = load_trajectory_tensor(pt_path, dimension="size", channels=3)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for b, tensor in enumerate(trajectories):
        traj = tensor.numpy()
        T = traj.shape[0]
        sx, sy, sz = traj[:, 0], traj[:, 1], traj[:, 2]
        prompt = prompts[b] if b < len(prompts) else f"sample_{b}"

        fig = plt.figure(figsize=(18, 5))

        # 1. 3D 轨迹: 以 size_x,size_y,size_z 空间中的路径可视化
        ax1 = fig.add_subplot(131, projection="3d")
        ax1.plot(sx, sy, sz, "b-", alpha=0.7, linewidth=2, label="size trajectory")
        ax1.scatter(sx[0], sy[0], sz[0], c="green", s=80, marker="o", label="start")
        ax1.scatter(sx[-1], sy[-1], sz[-1], c="red", s=80, marker="s", label="end")
        ax1.set_xlabel("size_x")
        ax1.set_ylabel("size_y")
        ax1.set_zlabel("size_z")
        ax1.set_title(f"Size 3D Trajectory: {prompt}")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. size_x vs size_y 平面图
        ax2 = fig.add_subplot(132)
        ax2.plot(sx, sy, "b-", alpha=0.7, linewidth=2)
        ax2.scatter(sx[0], sy[0], c="green", s=80, marker="o", label="start")
        ax2.scatter(sx[-1], sy[-1], c="red", s=80, marker="s", label="end")
        for i in range(0, T, 15):
            ax2.annotate(str(i), (sx[i], sy[i]), fontsize=8, alpha=0.7)
        ax2.set_xlabel("size_x")
        ax2.set_ylabel("size_y")
        ax2.set_title("Size XY Projection")
        ax2.grid(True, alpha=0.3)
        ax2.axis("equal")

        # 3. 时间序列
        ax3 = fig.add_subplot(133)
        frames = np.arange(T)
        ax3.plot(frames, sx, "r-", label="size_x", linewidth=2)
        ax3.plot(frames, sy, "g-", label="size_y", linewidth=2)
        ax3.plot(frames, sz, "b-", label="size_z", linewidth=2)
        ax3.set_xlabel("Frame")
        ax3.set_ylabel("Value")
        ax3.set_title("Size vs Time")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_prompt = "".join(c if c.isalnum() or c in (" ", "_") else "_" for c in prompt)
        save_path = out_dir / f"size_{b}_{safe_prompt}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ 已保存大小(size)可视化: {save_path}")
        plt.close()

    print(f"\n可视化完成！查看目录: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize size trajectories from a .pt file")
    parser.add_argument(
        "--pt-path",
        type=str,
        default="outputs/size/size_result.pt",
        help="Path to a generated size trajectory .pt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/size",
        help="Directory to save visualization images.",
    )

    args = parser.parse_args()

    pt_path = Path(args.pt_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"PT file not found: {pt_path}")

    visualize_size_trajectories(str(pt_path), str(Path(args.output_dir)))


if __name__ == "__main__":
    main()
