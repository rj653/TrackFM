"""
Trajectory normalization utilities.

Provides consistent normalization/denormalization for training and inference.
"""

import os
from typing import Optional, Tuple

import torch


class TrajectoryNormalizer:
    """
    Handle trajectory normalization and denormalization.

    Supports two normalization methods:
    - Z-score (mean_std): (x - mean) / std
    - Min-Max (min_max): (x - min) / (max - min)

    Usage:
        # Training
        normalizer = TrajectoryNormalizer("data/prepared")
        normalized = normalizer.normalize(data, method="mean_std")

        # Inference
        normalizer = TrajectoryNormalizer("data/prepared")
        denormalized = normalizer.denormalize(data, method="mean_std")
    """

    def __init__(self, stats_dir: str):
        """
        Initialize normalizer with statistics directory.

        Args:
            stats_dir: Directory containing mean.pt, std.pt, max.pt, min.pt files
        """
        self.stats_dir = stats_dir
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.max_val: Optional[torch.Tensor] = None
        self.min_val: Optional[torch.Tensor] = None

    def load_stats(self) -> None:
        """Load all normalization statistics from disk."""
        try:
            self.mean = torch.load(os.path.join(self.stats_dir, "mean.pt"))
            self.std = torch.load(os.path.join(self.stats_dir, "std.pt"))
            self.max_val = torch.load(os.path.join(self.stats_dir, "max.pt"))
            self.min_val = torch.load(os.path.join(self.stats_dir, "min.pt"))
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Normalization statistics not found in {self.stats_dir}. "
                f"Please run preprocessing first. Error: {e}"
            )

    def compute_and_save_stats(
        self, data: torch.Tensor, save_dir: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute normalization statistics and save to disk.

        Args:
            data: Tensor of shape [N, T, D] where N is batch, T is time, D is dimensions
            save_dir: Directory to save stats (defaults to self.stats_dir)

        Returns:
            Tuple of (max_val, min_val, mean, std)
        """
        save_dir = save_dir or self.stats_dir
        os.makedirs(save_dir, exist_ok=True)

        # Reshape to [N*T, D] for computing statistics
        reshaped_data = data.view(-1, data.size(-1))

        self.max_val = reshaped_data.max(dim=0).values.view(1, 1, -1)
        self.min_val = reshaped_data.min(dim=0).values.view(1, 1, -1)
        self.mean = reshaped_data.mean(dim=0).view(1, 1, -1)
        self.std = reshaped_data.std(dim=0).view(1, 1, -1)

        # Save to disk
        torch.save(self.max_val, os.path.join(save_dir, "max.pt"))
        torch.save(self.min_val, os.path.join(save_dir, "min.pt"))
        torch.save(self.mean, os.path.join(save_dir, "mean.pt"))
        torch.save(self.std, os.path.join(save_dir, "std.pt"))

        return self.max_val, self.min_val, self.mean, self.std

    def normalize(self, data: torch.Tensor, method: str = "mean_std") -> torch.Tensor:
        """
        Normalize trajectory data.

        Args:
            data: Tensor to normalize
            method: Normalization method ('mean_std' or 'min_max')

        Returns:
            Normalized tensor
        """
        if method == "mean_std":
            return self.normalize_mean_std(data)
        elif method == "min_max":
            return self.normalize_min_max(data)
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def denormalize(self, data: torch.Tensor, method: str = "mean_std") -> torch.Tensor:
        """
        Denormalize trajectory data.

        Args:
            data: Normalized tensor
            method: Normalization method used ('mean_std' or 'min_max')

        Returns:
            Denormalized tensor
        """
        if method == "mean_std":
            return self.denormalize_mean_std(data)
        elif method == "min_max":
            return self.denormalize_min_max(data)
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def normalize_mean_std(self, data: torch.Tensor) -> torch.Tensor:
        """
        Apply Z-score normalization: (x - mean) / std

        Args:
            data: Input tensor

        Returns:
            Normalized tensor
        """
        if self.mean is None or self.std is None:
            self.load_stats()

        assert self.mean is not None and self.std is not None
        return (data - self.mean) / (self.std + 1e-9)

    def denormalize_mean_std(self, data: torch.Tensor) -> torch.Tensor:
        """
        Reverse Z-score normalization: x * std + mean

        Args:
            data: Normalized tensor

        Returns:
            Denormalized tensor
        """
        if self.mean is None or self.std is None:
            self.load_stats()

        assert self.mean is not None and self.std is not None
        # Move stats to same device as data
        mean = self.mean.to(data.device)
        std = self.std.to(data.device)

        return data * (std + 1e-9) + mean

    def normalize_min_max(self, data: torch.Tensor) -> torch.Tensor:
        """
        Apply Min-Max normalization to [0, 1]: (x - min) / (max - min)

        Args:
            data: Input tensor

        Returns:
            Normalized tensor in [0, 1]
        """
        if self.max_val is None or self.min_val is None:
            self.load_stats()

        assert self.max_val is not None and self.min_val is not None
        return (data - self.min_val) / (self.max_val - self.min_val + 1e-9)

    def denormalize_min_max(self, data: torch.Tensor) -> torch.Tensor:
        """
        Reverse Min-Max normalization: x * (max - min) + min

        Args:
            data: Normalized tensor in [0, 1]

        Returns:
            Denormalized tensor
        """
        if self.max_val is None or self.min_val is None:
            self.load_stats()

        assert self.max_val is not None and self.min_val is not None
        # Move stats to same device as data
        max_val = self.max_val.to(data.device)
        min_val = self.min_val.to(data.device)

        return data * (max_val - min_val) + min_val
