"""Inference entrypoint for Motion Program v2."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.converters.keyframes_to_mars import convert_keyframes_to_mars_standard
from src.converters.mars.mars_converter import generate_json_from_keyframe_data_v1
from src.diffusion.text_encoder import build_text_encoder, encode_prompts
from src.utils.device import resolve_device

from .model import decode_predictions_to_program, load_motion_program_checkpoint
from .renderer import build_keyframe_json_from_program, render_program_to_fused_trajectory


def run_motion_program_inference(
    *,
    prompt: str,
    output_path: str,
    checkpoint_dir: str,
    image_path: str | None = None,
    mars_json_converter: str = "direct",
    smooth_window: int = 1,
    device: str = "cuda",
) -> dict:
    del smooth_window
    device_obj = resolve_device(device)
    bundle = load_motion_program_checkpoint(checkpoint_dir, device=device_obj)
    tokenizer, text_encoder, _ = build_text_encoder(
        bundle["text_encoder_name_or_path"],
        device=device_obj,
    )
    text_features = encode_prompts(
        prompts=[prompt],
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        device=device_obj,
    )
    with torch.no_grad():
        outputs = bundle["model"](
            text_hidden_states=text_features["encoder_hidden_states"],
            attention_mask=text_features["encoder_attention_mask"],
        )
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    program = decode_predictions_to_program(
        outputs,
        prompt=prompt,
        name=output_file.stem,
        image_path=image_path,
    )
    program_path = output_file.with_name(f"{output_file.stem}_program.json")
    program_path.write_text(json.dumps(program.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    fused = render_program_to_fused_trajectory(program).cpu()
    torch.save(fused, output_file)

    metadata_path = output_file.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": prompt,
                "generator": "motion_program_v2",
                "base_state_strategy": "fixed_defaults_unless_image_path_is_given",
                "deprecated_smooth_window": True,
                "model_dir": str(Path(checkpoint_dir)),
                "program_path": str(program_path),
                "shape": list(fused.shape),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    intermediate_json_path = output_file.with_name(f"{output_file.stem}_intermediate.json")
    keyframe_json = build_keyframe_json_from_program(program, image_path=image_path)
    intermediate_json_path.write_text(json.dumps(keyframe_json, ensure_ascii=False, indent=2), encoding="utf-8")

    mars_json_path = None
    if image_path is not None:
        mars_json_path = output_file.with_name(f"{output_file.stem}_mars.json")
        if mars_json_converter == "keyframes_to_mars":
            convert_keyframes_to_mars_standard(
                str(intermediate_json_path),
                output_path=str(mars_json_path),
                img_path=image_path,
            )
        else:
            mars_json_path.write_text(
                json.dumps(generate_json_from_keyframe_data_v1(keyframe_json), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    return {
        "output_path": str(output_file),
        "metadata_path": str(metadata_path),
        "intermediate_json_path": str(intermediate_json_path),
        "mars_json_path": str(mars_json_path) if mars_json_path is not None else None,
        "program_path": str(program_path),
        "shape": tuple(fused.shape),
    }
