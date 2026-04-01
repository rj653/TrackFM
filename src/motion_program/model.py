"""Unified predictor for fixed-slot Motion Program v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import (
    FRAME_COUNT,
    ID_TO_CHANNEL,
    ID_TO_PRIMITIVE,
    MAX_EVENT_SLOTS,
    MotionEvent,
    MotionProgram,
    build_default_base_state,
)


class MotionProgramPredictor(nn.Module):
    def __init__(
        self,
        *,
        text_hidden_size: int,
        hidden_size: int = 256,
        slot_count: int = MAX_EVENT_SLOTS,
        num_layers: int = 4,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.slot_count = int(slot_count)
        self.hidden_size = int(hidden_size)
        self.text_proj = nn.Linear(text_hidden_size, hidden_size)
        self.slot_queries = nn.Parameter(torch.randn(slot_count, hidden_size) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_size)
        self.active_head = nn.Linear(hidden_size, 1)
        self.channel_head = nn.Linear(hidden_size, 4)
        self.primitive_head = nn.Linear(hidden_size, 5)
        self.time_head = nn.Linear(hidden_size, 2)
        self.vec_a_head = nn.Linear(hidden_size, 3)
        self.vec_b_head = nn.Linear(hidden_size, 3)
        self.scalar_head = nn.Linear(hidden_size, 2)

    def forward(self, *, text_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        memory = self.text_proj(text_hidden_states)
        slots = self.slot_queries.unsqueeze(0).expand(memory.shape[0], -1, -1)
        decoded = self.decoder(slots, memory, memory_key_padding_mask=~attention_mask.bool())
        decoded = self.norm(decoded)
        return {
            "active_logits": self.active_head(decoded).squeeze(-1),
            "channel_logits": self.channel_head(decoded),
            "primitive_logits": self.primitive_head(decoded),
            "time_values": torch.sigmoid(self.time_head(decoded)),
            "vec_a": self.vec_a_head(decoded),
            "vec_b": self.vec_b_head(decoded),
            "scalars": self.scalar_head(decoded),
        }


def compute_motion_program_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    active_target = batch["active"]
    active_loss = F.binary_cross_entropy_with_logits(outputs["active_logits"], active_target)

    active_mask = active_target > 0.5
    if active_mask.any():
        channel_loss = F.cross_entropy(
            outputs["channel_logits"][active_mask],
            batch["channel"][active_mask],
        )
        primitive_loss = F.cross_entropy(
            outputs["primitive_logits"][active_mask],
            batch["primitive"][active_mask],
        )
        time_loss = F.l1_loss(outputs["time_values"][active_mask], batch["time"][active_mask])
        vec_a_loss = F.l1_loss(outputs["vec_a"][active_mask], batch["vec_a"][active_mask])
        vec_b_loss = F.l1_loss(outputs["vec_b"][active_mask], batch["vec_b"][active_mask])
        scalar_loss = F.l1_loss(outputs["scalars"][active_mask], batch["scalars"][active_mask])
    else:
        zero = outputs["active_logits"].new_tensor(0.0)
        channel_loss = primitive_loss = time_loss = vec_a_loss = vec_b_loss = scalar_loss = zero

    loss = active_loss + channel_loss + primitive_loss + time_loss + vec_a_loss + vec_b_loss + scalar_loss
    metrics = {
        "active_loss": float(active_loss.detach().cpu()),
        "channel_loss": float(channel_loss.detach().cpu()),
        "primitive_loss": float(primitive_loss.detach().cpu()),
        "time_loss": float(time_loss.detach().cpu()),
        "vec_a_loss": float(vec_a_loss.detach().cpu()),
        "vec_b_loss": float(vec_b_loss.detach().cpu()),
        "scalar_loss": float(scalar_loss.detach().cpu()),
    }
    return loss, metrics


def decode_predictions_to_program(
    outputs: dict[str, torch.Tensor],
    *,
    prompt: str,
    width: int = 400,
    height: int = 400,
    time: float = 2.0,
    frame_count: int = FRAME_COUNT,
    name: str = "motion_program",
    image_path: str | None = None,
    active_threshold: float = 0.5,
) -> MotionProgram:
    active = torch.sigmoid(outputs["active_logits"][0]) > active_threshold
    channel_ids = torch.argmax(outputs["channel_logits"][0], dim=-1)
    primitive_ids = torch.argmax(outputs["primitive_logits"][0], dim=-1)
    time_values = outputs["time_values"][0].clamp(0.0, 1.0)
    vec_a = outputs["vec_a"][0]
    vec_b = outputs["vec_b"][0]
    scalars = outputs["scalars"][0]

    events: list[MotionEvent] = []
    for idx in range(active.shape[0]):
        if not bool(active[idx]):
            continue
        start = int(round(float(time_values[idx, 0]) * 59.0))
        end = int(round(float(time_values[idx, 1]) * 59.0))
        if end < start:
            start, end = end, start
        events.append(
            MotionEvent(
                active=True,
                channel=ID_TO_CHANNEL[int(channel_ids[idx])],
                primitive=ID_TO_PRIMITIVE[int(primitive_ids[idx])],
                start_frame=start,
                end_frame=end,
                vec_a=vec_a[idx].detach().cpu().tolist(),
                vec_b=vec_b[idx].detach().cpu().tolist(),
                scalar_a=float(scalars[idx, 0].detach().cpu()),
                scalar_b=float(scalars[idx, 1].detach().cpu()),
            )
        )

    program = MotionProgram(
        version="v2",
        width=width,
        height=height,
        time=time,
        frame_count=frame_count,
        name=name,
        base_state=build_default_base_state(image_path=image_path),
        events=events,
    )
    return program


def save_motion_program_checkpoint(
    *,
    save_dir: str | Path,
    model: MotionProgramPredictor,
    text_encoder_name_or_path: str,
    training_config: dict[str, Any],
) -> None:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "text_hidden_size": int(model.text_proj.in_features),
            "hidden_size": int(model.hidden_size),
            "slot_count": int(model.slot_count),
        },
        "text_encoder_name_or_path": text_encoder_name_or_path,
        "training_config": training_config,
    }
    torch.save(payload, save_path / "model.pt")
    (save_path / "training_config.json").write_text(
        json.dumps(training_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_motion_program_checkpoint(checkpoint_dir: str | Path, *, device: torch.device) -> dict[str, Any]:
    payload = torch.load(Path(checkpoint_dir) / "model.pt", map_location=device)
    config = dict(payload["model_config"])
    model = MotionProgramPredictor(
        text_hidden_size=int(config["text_hidden_size"]),
        hidden_size=int(config["hidden_size"]),
        slot_count=int(config["slot_count"]),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return {
        "model": model,
        "text_encoder_name_or_path": payload["text_encoder_name_or_path"],
        "training_config": payload.get("training_config", {}),
    }
