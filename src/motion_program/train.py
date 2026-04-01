"""Training entrypoint for Motion Program v2."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.diffusion.text_encoder import build_text_encoder, encode_prompts
from src.utils.device import resolve_device

from .dataset import MotionProgramDataset
from .model import MotionProgramPredictor, compute_motion_program_loss, save_motion_program_checkpoint


def run_motion_program_training(
    *,
    data_dir: str,
    model_dir: str,
    text_encoder_name_or_path: str = "BAAI/bge-base-zh-v1.5",
    batch_size: int = 32,
    epochs: int = 50,
    learning_rate: float = 3e-4,
    device: str = "cuda",
) -> dict:
    device_obj = resolve_device(device)
    dataset = MotionProgramDataset(data_dir)
    dataset.load_data()
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=MotionProgramDataset.collate_fn,
    )
    tokenizer, text_encoder, hidden_size = build_text_encoder(text_encoder_name_or_path, device=device_obj)
    model = MotionProgramPredictor(text_hidden_size=hidden_size).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()
    for _epoch in range(int(epochs)):
        for batch in dataloader:
            optimizer.zero_grad(set_to_none=True)
            text_features = encode_prompts(
                prompts=batch["prompts"],
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                device=device_obj,
            )
            outputs = model(
                text_hidden_states=text_features["encoder_hidden_states"],
                attention_mask=text_features["encoder_attention_mask"],
            )
            loss, _ = compute_motion_program_loss(
                outputs,
                {
                    key: value.to(device_obj)
                    for key, value in batch.items()
                    if key != "prompts"
                },
            )
            loss.backward()
            optimizer.step()

    save_motion_program_checkpoint(
        save_dir=model_dir,
        model=model,
        text_encoder_name_or_path=text_encoder_name_or_path,
        training_config={
            "data_dir": str(Path(data_dir)),
            "model_dir": str(Path(model_dir)),
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "learning_rate": float(learning_rate),
            "base_state_strategy": "program_json_only_defaults_at_inference",
            "event_slot_count": int(model.slot_count),
        },
    )
    return {
        "final_model_dir": str(Path(model_dir)),
        "checkpoint_dir": str(Path(model_dir)),
    }
