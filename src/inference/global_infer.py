"""Global inference wrapper using Motion Program v2."""

from __future__ import annotations

from src.motion_program.infer import run_motion_program_inference


def run_global_dim_inference(
    *,
    prompt: str,
    output_path: str,
    checkpoint_root_dir: str,
    data_root_dir: str,
    qwen_api_key: str | None = None,
    model_dir: str | None = None,
    scheduler_name: str | None = None,
    guidance_scale: float = 2.0,
    num_steps: int = 50,
    smooth_window: int = 20,
    device: str = "cuda",
    image_path: str | None = None,
    mars_json_converter: str = "direct",
) -> dict:
    del data_root_dir, qwen_api_key, model_dir, scheduler_name, guidance_scale, num_steps
    return run_motion_program_inference(
        prompt=prompt,
        output_path=output_path,
        checkpoint_dir=checkpoint_root_dir,
        image_path=image_path,
        mars_json_converter=mars_json_converter,
        smooth_window=smooth_window,
        device=device,
    )


__all__ = ["run_global_dim_inference"]
