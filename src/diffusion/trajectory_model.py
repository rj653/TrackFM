"""Trajectory transformer factory."""

from __future__ import annotations

from diffusers import StableAudioDiTModel


def build_trajectory_transformer(
    *,
    channels: int,
    text_hidden_size: int,
    sample_size: int = 60,
) -> StableAudioDiTModel:
    """Build a compact StableAudio-style DiT for 1D trajectories."""

    return StableAudioDiTModel(
        sample_size=sample_size,
        in_channels=channels,
        out_channels=channels,
        num_layers=4,
        attention_head_dim=32,
        num_attention_heads=8,
        num_key_value_attention_heads=8,
        cross_attention_dim=256,
        cross_attention_input_dim=text_hidden_size,
        global_states_input_dim=text_hidden_size,
        time_proj_dim=256,
    )
