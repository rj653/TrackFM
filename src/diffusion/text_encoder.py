"""Frozen text encoder helpers for trajectory diffusion."""

from __future__ import annotations

from typing import Sequence

import torch
from transformers import AutoModel, AutoTokenizer

from src.utils.huggingface import load_pretrained_once


def build_text_encoder(
    name_or_path: str,
    *,
    device: torch.device,
):
    """Build a frozen tokenizer + encoder pair."""

    tokenizer = load_pretrained_once(AutoTokenizer.from_pretrained, name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token or tokenizer.unk_token

    text_encoder = load_pretrained_once(AutoModel.from_pretrained, name_or_path)
    text_encoder.requires_grad_(False)
    text_encoder.eval()
    text_encoder.to(device)

    hidden_size = int(text_encoder.config.hidden_size)
    return tokenizer, text_encoder, hidden_size


@torch.no_grad()
def encode_prompts(
    *,
    prompts: Sequence[str],
    tokenizer,
    text_encoder,
    device: torch.device,
    max_length: int = 64,
):
    """Encode prompts into token-level and pooled hidden states."""

    model_max_length = getattr(tokenizer, "model_max_length", max_length)
    if not isinstance(model_max_length, int) or model_max_length <= 0 or model_max_length > 4096:
        model_max_length = max_length

    encoded = tokenizer(
        list(prompts),
        padding="max_length",
        truncation=True,
        max_length=min(max_length, model_max_length),
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    outputs = text_encoder(**encoded)
    token_hidden_states = outputs.last_hidden_state
    attention_mask = encoded["attention_mask"].to(dtype=torch.bool)
    pooled_hidden_states = masked_mean_pool(token_hidden_states, attention_mask).unsqueeze(1)

    return {
        "encoder_hidden_states": token_hidden_states,
        "encoder_attention_mask": attention_mask,
        "global_hidden_states": pooled_hidden_states,
    }


def masked_mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token states with padding masked out."""

    mask = attention_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts
