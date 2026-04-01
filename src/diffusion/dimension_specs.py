from __future__ import annotations

from dataclasses import dataclass
from typing import Type

from src.datasets.opacity_dataset import OpacityDataset
from src.datasets.position_dataset import PositionDataset
from src.datasets.rotation_dataset import RotationDataset
from src.datasets.size_dataset import SizeDataset


@dataclass(frozen=True)
class DimensionSpec:
    """Static spec describing one trajectory dimension."""
    name: str
    channels: int
    traj_filename: str
    prompts_filename: str
    dataset_cls: Type


POSITION_SPEC = DimensionSpec(
    name="position",
    channels=3,
    traj_filename="traj_label_position.pt",
    prompts_filename="prompts_position.csv",
    dataset_cls=PositionDataset,
)

SIZE_SPEC = DimensionSpec(
    name="size",
    channels=3,
    traj_filename="traj_label_size.pt",
    prompts_filename="prompts_size.csv",
    dataset_cls=SizeDataset,
)

ROTATION_SPEC = DimensionSpec(
    name="rotation",
    channels=1,
    traj_filename="traj_label_rotation.pt",
    prompts_filename="prompts_rotation.csv",
    dataset_cls=RotationDataset,
)

OPACITY_SPEC = DimensionSpec(
    name="opacity",
    channels=1,
    traj_filename="traj_label_opacity.pt",
    prompts_filename="prompts_opacity.csv",
    dataset_cls=OpacityDataset,
)
