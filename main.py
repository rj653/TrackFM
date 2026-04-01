import os
import json
import sys
import importlib
from pathlib import Path
from typing import List, Optional
from dotenv import find_dotenv,load_dotenv
# Disable tokenizers parallelism to avoid fork warnings with DataLoader workers
os.environ["TOKENIZERS_PARALLELISM"] = "false"
load_dotenv()
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.diffusion.dimension_registry import resolve_dimension_path
from src.utils.logger import setup_logging
from src.utils.paths import get_config_value, get_path
from src.utils.removed_features import build_removed_trajectory_dit_message
import torch
import numpy as np

app = typer.Typer(
    name="mars",
    help="🎨 AIGC Motion Effects Generation with Diffusion Models",
    add_completion=False,
)
console = Console()


def _exit_removed_trajectory_dit(feature: str) -> None:
    console.print(f"[bold red]✗[/bold red] {build_removed_trajectory_dit_message(feature)}")
    raise typer.Exit(code=1)


def _run_trajectory_runner(fn, *, success_label: str, **kwargs):
    result = fn(**kwargs)
    console.print(f"[bold green]✓[/bold green] {success_label}")
    for key in (
        "final_model_dir",
        "checkpoint_dir",
        "output_path",
        "metadata_path",
        "program_path",
        "intermediate_json_path",
        "mars_json_path",
    ):
        if key in result:
            value = result[key]
            if value:
                console.print(f"{key}: {value}")
    if "shape" in result:
        console.print(f"shape: {result['shape']}")
    return result


def _setup_cli_logging(*, verbose: bool, log_file: Optional[str] = None) -> None:
    setup_logging(
        level="DEBUG" if verbose else "INFO",
        log_file=log_file,
        verbose=verbose,
    )


def _print_motion_program_v2_notice() -> None:
    console.print(
        "[yellow]Note:[/yellow] `infer-global` now runs Motion Program v2 directly from "
        "`--checkpoint-root-dir`. Compatibility options "
        "`--data-root-dir`, `--model-dir`, `--scheduler`, `--num-steps`, "
        "`--smooth-window`, `--guide`, and `--api-key` are accepted for one "
        "transition cycle but ignored."
    )
    console.print(
        "[dim]Inference base_state defaults: position=[0,0,0], size=[1,1,1], "
        "rotation=[0,0,0], opacity=1, anchor=[0.5,0.5], img=--image or generated.[/dim]"
    )


def _require_env_api_key(
    api_key: Optional[str],
    *,
    env_name: str = "QWEN_API_KEY",
    option_name: str = "--api-key",
) -> str:
    resolved = api_key or os.environ.get(env_name)
    if resolved:
        return resolved
    console.print(
        f"[bold red]✗[/bold red] {env_name} is required. "
        f"Use {option_name} or set {env_name}."
    )
    raise typer.Exit(code=1)


def _run_dimension_preprocess(
    *,
    dataset_cls,
    dimension_name: str,
    channels: int,
    json_dir: str,
    dimension_csv: str,
    save_dir: str,
) -> None:
    console.print(f"[bold green]{dimension_name.title()} Dimension Preprocessing[/bold green]")
    console.print(f"JSON Dir: {json_dir}")
    console.print(f"Dimension CSV: {dimension_csv}")
    console.print(f"Save Dir: {save_dir}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"Preprocessing {dimension_name} data...", total=None)
        dataset = dataset_cls(
            json_dir=json_dir,
            dimension_csv=dimension_csv,
            save_dir=save_dir,
        )
        images, _, trajectories = dataset.preprocess_file2data()
        progress.update(task, completed=True)

    console.print(f"[bold green]✓[/bold green] {dimension_name.title()} preprocessing completed!")
    console.print(f"Valid samples: {len(images)}")
    console.print(f"Trajectory shape: ({len(trajectories)}, 60, {channels})")
    console.print(f"Output files saved to: {save_dir}")


def _import_attr(module_name: str, attr_name: str):
    return getattr(importlib.import_module(module_name), attr_name)


def _run_dimension_training_cmd(
    *,
    name: str,
    trainer_module: str,
    trainer_attr: str,
    success_label: str,
    json_dir: str,
    dimension_csv: str,
    data_root_dir: str,
    checkpoint_root_dir: str,
    checkpoint: Optional[str],
    batch_size: int,
    epochs: int,
    learning_rate: float,
    training_mode: str,
    text_encoder: str,
    guide_scale: float,
    prompt_drop_rate: float,
    smooth_lambda: float,
    lr_scheduler_name: str,
    lr_warmup_steps: int,
    max_grad_norm: float,
    min_snr_gamma: float,
    gradient_checkpointing: bool,
    use_ema: bool,
    ema_decay: float,
    use_cfg: bool,
    resume: bool,
    device: str,
) -> None:
    save_dir, model_dir = _dimension_train_paths(
        name,
        data_root_dir=data_root_dir,
        checkpoint_root_dir=checkpoint_root_dir,
    )
    runner = _import_attr(trainer_module, trainer_attr)
    _run_trajectory_runner(
        runner,
        success_label=success_label,
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_dir=save_dir,
        model_dir=model_dir,
        checkpoint=checkpoint,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        training_mode=training_mode,
        text_encoder_name_or_path=text_encoder,
        cfg_scale=guide_scale,
        cfg_dropout=prompt_drop_rate,
        use_cfg=use_cfg,
        smoothness_lambda=smooth_lambda,
        lr_scheduler_name=lr_scheduler_name,
        lr_warmup_steps=lr_warmup_steps,
        max_grad_norm=max_grad_norm,
        min_snr_gamma=min_snr_gamma,
        gradient_checkpointing=gradient_checkpointing,
        use_ema=use_ema,
        ema_decay=ema_decay,
        resume=resume,
        device=device,
    )


def _run_dimension_inference_cmd(
    *,
    inference_module: str,
    inference_attr: str,
    success_label: str,
    prompts: List[str],
    checkpoint: str,
    output: str,
    data_dir: str,
    scheduler: Optional[str],
    guide_scale: float,
    num_steps: int,
    device: str,
    use_smoothing: bool,
) -> None:
    runner = _import_attr(inference_module, inference_attr)
    _run_trajectory_runner(
        runner,
        success_label=success_label,
        prompts=prompts,
        checkpoint=checkpoint,
        output_path=output,
        data_dir=data_dir,
        scheduler_name=scheduler,
        guidance_scale=guide_scale,
        num_steps=num_steps,
        device=device,
        use_smoothing=use_smoothing,
    )


def _dimension_train_paths(name: str, *, data_root_dir: str, checkpoint_root_dir: str):
    return (
        resolve_dimension_path(name, kind="data", root_dir=data_root_dir, root_key="prepared_data_root"),
        resolve_dimension_path(name, kind="checkpoint", root_dir=checkpoint_root_dir, root_key="checkpoint_root"),
    )


def _dimension_data_dir(name: str, *, data_root_dir: str) -> str:
    return resolve_dimension_path(
        name,
        kind="data",
        root_dir=data_root_dir,
        root_key="prepared_data_root",
    )


@app.command(name="vlm")
def vlm_cmd(
    image: str = typer.Argument(..., help="Input image path"),
    max_objects: int = typer.Option(
        int(get_config_value("vlm_max_objects", 8)),
        "--max-objects",
        help="Max objects to return",
    ),
    num_motions: int = typer.Option(
        int(get_config_value("vlm_num_motions", 3)),
        "--num-motions",
        help="Number of motion prompts per object",
    ),
    model: str = typer.Option(
        str(get_config_value("qwen_vl_model", "qwen-vl-plus")),
        "--model",
        help="Qwen-VL model name (DashScope)",
    ),
    motion_model: str = typer.Option(
        str(get_config_value("qwen_motion_model", "qwen-turbo")),
        "--motion-model",
        help="Text model for motion prompt generation",
    ),
    no_motions: bool = typer.Option(
        False, "--no-motions", help="Disable motion prompt generation"
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Qwen API key (or set QWEN_API_KEY env var)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed logs"),
    log_file: Optional[str] = typer.Option(None, "--log-file", help="Save logs to file"),
):
    """🖼️ VLM object recognition + motion prompt proposals.

    Writes a structured JSON to outputs/vlm and prints a quick summary:
    object label + first motion prompt.
    """

    _setup_cli_logging(verbose=verbose, log_file=log_file)
    qwen_api_key = _require_env_api_key(api_key)

    out_dir = get_path("vlm_output_dir", "outputs/vlm")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image).stem
    out_path = out_dir / f"{stem}_vlm.json"
    vlm_language = str(get_config_value("vlm_language", "zh"))

    try:
        from src.vlm.qwen_vl_objects import recognize_objects_with_qwen_vl, QwenVLError
        result = recognize_objects_with_qwen_vl(
            image,
            qwen_api_key=qwen_api_key,
            model=model,
            max_objects=max_objects,
            with_motion_prompts=not no_motions,
            num_motion_prompts=num_motions,
            motion_model=motion_model,
            language=vlm_language,
        )
    except (Exception, FileNotFoundError) as e:
        console.print(f"[bold red]✗[/bold red] {e}")
        raise typer.Exit(code=1)

    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(f"[bold green]✓[/bold green] Saved: {out_path}")

    objects = result.get("objects", [])
    if not objects:
        console.print("No objects found.")
        raise typer.Exit(code=0)

    console.print("\n[bold]Objects[/bold]")
    for obj in objects:
        label = obj.get("label", "unknown")
        motions = obj.get("motion_prompts") or []
        first_motion = motions[0] if motions else "(no motion prompt)"
        console.print(f"- {label}: {first_motion}")


@app.command(name="sam2-vlm")
def sam2_vlm_cmd(
    image: str = typer.Argument(..., help="Input image path"),
    sam2_model_size: str = typer.Option(
        str(get_config_value("sam2_vlm_model_size", "tiny")),
        "--sam2-model-size",
        help="SAM2 model size (tiny/small/base-plus/large)",
    ),
    sam2_topk: int = typer.Option(
        int(get_config_value("sam2_vlm_topk", 15)),
        "--sam2-topk",
        help="Top-K SAM2 masks to keep",
    ),
    sam2_device: Optional[str] = typer.Option(
        None, "--sam2-device", help="Device for SAM2 (e.g. cuda, cpu)"
    ),
    min_area: int = typer.Option(
        int(get_config_value("sam2_vlm_min_area", 800)),
        "--min-area",
        help="Minimum mask area to keep",
    ),
    keep_meaningless: bool = typer.Option(
        False,
        "--keep-meaningless",
        help="Keep meaningless segments as meaningful=false (default: skip)",
    ),
    vlm_model: str = typer.Option(
        str(get_config_value("qwen_vl_model", "qwen-vl-plus")),
        "--vlm-model",
        help="Qwen-VL model name (DashScope)",
    ),
    motion_model: str = typer.Option(
        str(get_config_value("qwen_motion_model", "qwen-turbo")),
        "--motion-model",
        help="Text model for motion prompt generation",
    ),
    num_motions: int = typer.Option(
        int(get_config_value("sam2_vlm_num_motions", 3)),
        "--num-motions",
        help="Number of motion prompts per object",
    ),
    language: str = typer.Option(
        str(get_config_value("sam2_vlm_language", "zh")),
        "--language",
        help="zh/en",
    ),
    timeout_s: float = typer.Option(
        float(get_config_value("sam2_vlm_timeout_s", 60.0)),
        "--timeout",
        help="Request timeout seconds",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Qwen API key (or set QWEN_API_KEY env var)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed logs"),
    log_file: Optional[str] = typer.Option(None, "--log-file", help="Save logs to file"),
):
    """✂️🖼️ SAM2 segmentation -> per-object VLM recognition + motion prompts.

    Writes an aggregated JSON to outputs/vlm and prints a quick summary for
    meaningful objects: label + first motion prompt.
    """

    _setup_cli_logging(verbose=verbose, log_file=log_file)
    qwen_api_key = _require_env_api_key(api_key)

    from src.pipelines.sam2_vlm_pipeline import run_sam2_vlm_pipeline

    out_dir = get_path("vlm_output_dir", "outputs/vlm")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = run_sam2_vlm_pipeline(
            image_path=image,
            output_dir=out_dir,
            sam2_model_size=sam2_model_size,
            sam2_topk=sam2_topk,
            sam2_device=sam2_device,
            min_area=min_area,
            keep_meaningless=keep_meaningless,
            qwen_api_key=qwen_api_key,
            vlm_model=vlm_model,
            motion_model=motion_model,
            num_motion_prompts=num_motions,
            language=language,
            timeout_s=timeout_s,
        )
    except Exception as e:
        console.print(f"[bold red]✗[/bold red] {e}")
        raise typer.Exit(code=1)

    objects = result.get("objects", [])
    if not objects:
        console.print("No objects found.")
    else:
        console.print("\n[bold]Objects[/bold]")
        for obj in objects:
            if not obj.get("meaningful"):
                continue
            label = obj.get("label") or "unknown"
            motions = obj.get("motion_prompts") or []
            first_motion = motions[0] if motions else "(no motion prompt)"
            console.print(f"- {label}: {first_motion}")

    console.print(f"[bold green]✓[/bold green] Saved: {result['output_json']}")


@app.command(name="infer-global")
def infer_global_cmd(
    prompt: str = typer.Argument(
        ..., help="Global motion description prompt (中文/英文均可)"
    ),
    output: str = typer.Option(
        str(get_path("global_output", "outputs/global/multi_dim_result.pt")),
        "--output",
        "-o",
        help="Output .pt path for fused 10-channel trajectory",
    ),
    checkpoint_root_dir: str = typer.Option(
        str(get_path("motion_program_checkpoint", "checkpoints/motion_program")),
        "--checkpoint-root-dir",
        help="Motion Program checkpoint directory",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    model_dir: Optional[str] = typer.Option(
        str(get_path("global_model_dir", "outputs/global/multi_dim_result_models")),
        "--model-dir",
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    scheduler: Optional[str] = typer.Option(
        str(get_config_value("global_infer_scheduler", "ddim")),
        "--scheduler",
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    num_steps: int = typer.Option(
        int(get_config_value("global_infer_num_steps", 50)),
        "--num-steps",
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    smooth_window: int = typer.Option(
        int(get_config_value("global_infer_smooth_window", 21)),
        "--smooth-window",
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    image: Optional[str] = typer.Option(
        None,
        "--image",
        "-i",
        help="Image path used for layers/img and Mars conversion (optional)",
    ),
    mars_converter: str = typer.Option(
        str(get_config_value("global_infer_mars_converter", "direct")),
        "--mars-converter",
        help="Mars JSON converter: direct or keyframes_to_mars",
    ),
    guide_scale: float = typer.Option(
        float(get_config_value("global_infer_guide_scale", 2.0)),
        "--guide",
        "-g",
        min=0.0,
        max=5.0,
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    device: str = typer.Option(
        "cuda", "--device", "-d", help="Device to run on (cuda/cpu)"
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Deprecated compatibility option; ignored by Motion Program v2",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show detailed logs"
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="Save logs to file"
    ),
):
    """🔗 Global inference with Motion Program v2."""

    _setup_cli_logging(verbose=verbose, log_file=log_file)
    _print_motion_program_v2_notice()

    from src.inference.global_infer import run_global_dim_inference

    _run_trajectory_runner(
        run_global_dim_inference,
        success_label="Global trajectory inference completed",
        prompt=prompt,
        output_path=output,
        checkpoint_root_dir=checkpoint_root_dir,
        data_root_dir=data_root_dir,
        qwen_api_key=api_key,
        model_dir=model_dir,
        scheduler_name=scheduler,
        guidance_scale=guide_scale,
        num_steps=num_steps,
        smooth_window=smooth_window,
        device=device,
        image_path=image,
        mars_json_converter=mars_converter,
    )


@app.command(name="preprocess-motion-program")
def preprocess_motion_program_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframes")),
        "--json-dir",
        help="Raw multi-layer JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("motion_program_prompt_csv", "data/dataset/prompts/img_prompt.csv")),
        "--dimension-csv",
        help="Prompt CSV containing 原始描述 or dimension prompts",
    ),
    output_dir: str = typer.Option(
        str(get_path("motion_program_data", "data/prepared_motion_program")),
        "--output-dir",
        help="Output directory for Motion Program data",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """📦 Compile raw multi-layer keyframes into Motion Program v2 training data."""

    _setup_cli_logging(verbose=verbose)
    from src.motion_program.dataset import preprocess_motion_program_dataset

    result = preprocess_motion_program_dataset(
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        save_dir=output_dir,
    )
    console.print("[bold green]✓[/bold green] Motion Program preprocessing completed")
    for key, value in result.items():
        console.print(f"{key}: {value}")


@app.command(name="train-motion-program")
def train_motion_program_cmd(
    data_dir: str = typer.Option(
        str(get_path("motion_program_data", "data/prepared_motion_program")),
        "--data-dir",
        help="Preprocessed Motion Program data directory",
    ),
    model_dir: str = typer.Option(
        str(get_path("motion_program_checkpoint", "checkpoints/motion_program")),
        "--model-dir",
        help="Output Motion Program checkpoint directory",
    ),
    text_encoder: str = typer.Option(
        str(get_config_value("training_text_encoder", "BAAI/bge-base-zh-v1.5")),
        "--text-encoder",
        help="Text encoder model id or local path",
    ),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    epochs: int = typer.Option(50, "--epochs", "-e", help="Training epochs"),
    learning_rate: float = typer.Option(3e-4, "--lr", help="Learning rate"),
    device: str = typer.Option("cuda", "--device", "-d", help="Device to run on (cuda/cpu)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """🎯 Train the unified Motion Program predictor."""

    _setup_cli_logging(verbose=verbose)
    from src.motion_program.train import run_motion_program_training

    _run_trajectory_runner(
        run_motion_program_training,
        success_label="Motion Program training completed",
        data_dir=data_dir,
        model_dir=model_dir,
        text_encoder_name_or_path=text_encoder,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
    )


@app.command()
def infer(
    prompt: List[str] = typer.Argument(
        ..., help="ImageNet class labels for official diffusers DiT generation"
    ),
    model: str = typer.Option(
        "facebook/DiT-XL-2-256",
        "--model",
        "--checkpoint",
        "-m",
        "-c",
        help="Official diffusers DiT model id or local path",
    ),
    output: str = typer.Option(
        "outputs/dit/result.png", "--output", "-o", help="Output image file path"
    ),
    guide: float = typer.Option(
        4.0, "--guide", "-g", min=0.0, max=10.0, help="Classifier-Free Guidance weight"
    ),
    scheduler: str = typer.Option(
        "dpm_solver",
        "--scheduler",
        help="diffusers scheduler: ddpm / ddim / dpm_solver / euler / euler_a",
    ),
    num_steps: int = typer.Option(
        50,
        "--num-steps",
        help="Number of official diffusers inference steps",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed for deterministic generation",
    ),
    local_files_only: bool = typer.Option(
        False,
        "--local-files-only",
        help="Load the model only from local cache or a local directory",
    ),
    device: str = typer.Option(
        "cuda", "--device", "-d", help="Device to run on (cuda/cpu)"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose logging"
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="Save logs to file"
    ),
):
    """
    🚀 Run official diffusers DiT image inference

    Examples:
        mars infer "white shark" --model facebook/DiT-XL-2-256

        mars infer "white shark" "umbrella" --scheduler ddim --num-steps 30

        mars infer "goldfish" --seed 42 --local-files-only
    """
    _setup_cli_logging(verbose=verbose, log_file=log_file)

    console.print("[bold green]Mars Inference[/bold green]")
    console.print(f"Prompts: {prompt}")
    console.print(f"Model: {model}")
    console.print(f"Output: {output}")
    console.print(f"Guide weight: {guide}")
    console.print(f"Scheduler: {scheduler}")
    console.print(f"Inference steps: {num_steps}")
    if seed is not None:
        console.print(f"Seed: {seed}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running inference...", total=None)
        try:
            from src.inference.pipeline import run_inference
            run_inference(
                prompts=prompt,
                model_id=model,
                output_path=output,
                guidance_scale=guide,
                scheduler_name=scheduler,
                num_steps=num_steps,
                seed=seed,
                local_files_only=local_files_only,
                device=device,
            )
            progress.update(task, completed=True)
            console.print("[bold green]✓[/bold green] Inference completed!")
        except Exception as e:
            progress.stop()
            console.print(f"[bold red]✗[/bold red] Error: {e}")
            raise typer.Exit(code=1)


@app.command()
def train(
    keyframes_dir: Optional[str] = typer.Option(
        None, "--keyframes", help="Directory with per-layer JSON keyframes"
    ),
    prompt_csv: Optional[str] = typer.Option(
        None, "--prompts", help="CSV file with prompts"
    ),
    checkpoint: Optional[str] = typer.Option(
        None, "--checkpoint", "-c", help="Checkpoint to resume from"
    ),
    output_dir: str = typer.Option(
        "checkpoints/training", "--output", "-o", help="Training output directory"
    ),
    batch_size: int = typer.Option(
        32, "--batch-size", "-b", help="Training batch size"
    ),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Number of training epochs"),
    learning_rate: float = typer.Option(5e-5, "--lr", help="Learning rate"),
    resume: bool = typer.Option(False, "--resume", help="Resume from last checkpoint"),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose logging"
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="Save logs to file"
    ),
):
    """
    🔥 Train DiT model with trajectory data

    Examples:
        mars train --keyframes data/keyframes --prompts data/prompts.csv

        mars train --checkpoint checkpoints/dit_main --resume --verbose
    """
    _setup_cli_logging(verbose=verbose, log_file=log_file)

    _exit_removed_trajectory_dit("Trajectory DiT training")


@app.command()
def preprocess(
    raw_keyframes: str = typer.Argument(
        "data/dataset/keyframe", help="Directory with raw multi-layer JSON keyframes"
    ),
    prompt_csv: str = typer.Argument(
        "data/dataset/prompts/img_prompt.csv",
        help="CSV file with img_name and prompt columns",
    ),
    output_keyframes: str = typer.Option(
        "data/prepared/keyframes",
        "--output-keyframes",
        "-ok",
        help="Output directory for preprocessed keyframes",
    ),
    output_csv: str = typer.Option(
        "data/prepared/prompts.csv", "--output-csv", "-oc", help="Output CSV file"
    ),
    clear: bool = typer.Option(
        False, "--clear", help="Clear existing preprocessed data"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose logging"
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="Save logs to file"
    ),
):
    """
    📦 Preprocess raw multi-layer keyframes into per-layer format

    This converts multi-layer Mars JSON files into single-layer files
    that can be used for training. Each layer becomes a separate file.

    Examples:
        mars preprocess data/raw_keyframes data/prompts.csv

        mars preprocess raw/ prompts.csv -ok keyframes_out/ --clear -v
    """
    _setup_cli_logging(verbose=verbose, log_file=log_file)

    from src.datasets.preprocess import preprocess_dataset

    console.print("[bold green]Mars Dataset Preprocessing[/bold green]")
    console.print(f"Raw keyframes: {raw_keyframes}")
    console.print(f"Prompt CSV: {prompt_csv}")
    console.print(f"Output keyframes: {output_keyframes}")
    console.print(f"Output CSV: {output_csv}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Preprocessing dataset...", total=None)
        try:
            num_samples = preprocess_dataset(
                raw_keyframes_dir=raw_keyframes,
                img_prompt_csv=prompt_csv,
                output_keyframes_dir=output_keyframes,
                output_prompt_csv=output_csv,
                clear_existing=clear,
            )
            progress.update(task, completed=True)
            console.print(
                f"[bold green]✓[/bold green] Preprocessing completed: {num_samples} samples"
            )
        except Exception as e:
            progress.stop()
            console.print(f"[bold red]✗[/bold red] Error: {e}")
            raise typer.Exit(code=1)


@app.command()
def retrieve(
    prompt: str = typer.Argument(
        ..., help="Text prompt for trajectory retrieval"
    ),
    prompts_csv: str = typer.Option(
        "data/prepared/prompts.csv",
        "--prompts-csv",
        help="Prompts CSV file path"
    ),
    keyframes_dir: str = typer.Option(
        "data/prepared/keyframes",
        "--keyframes-dir",
        help="Keyframes directory path"
    ),
    top_k: int = typer.Option(
        5, "--top-k", "-k", help="Number of similar trajectories to retrieve"
    ),
    output: str = typer.Option(
        "outputs/retrieval_result.json", "--output", "-o", help="Output JSON file"
    ),
    aggregation: str = typer.Option(
        "weighted_mean", "--aggregation", "-a",
        help="Aggregation method (weighted_mean, mean, max)"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose logging"
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="Save logs to file"
    ),
):
    """
    🎯 Retrieve and synthesize trajectories from dataset

    Examples:
        mars retrieve "伸缩跳动" --top-k 5

        mars retrieve "左右摇晃" --aggregation mean -o outputs/test.json

        mars retrieve "向外飞出" --top-k 8 --verbose
    """
    _setup_cli_logging(verbose=verbose, log_file=log_file)

    console.print("[bold green]Mars Trajectory Retrieval[/bold green]")
    console.print(f"Prompt: {prompt}")
    console.print(f"Top-K: {top_k}")
    console.print(f"Aggregation: {aggregation}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Retrieving trajectories...", total=None)
        try:
            from src.inference.search import run_retrieval_inference
            run_retrieval_inference(
                user_prompt=prompt,
                prompts_csv=prompts_csv,
                keyframes_dir=keyframes_dir,
                top_k=top_k,
                output_json=output,
                aggregation=aggregation
            )
            progress.update(task, completed=True)
            console.print("[bold green]✓[/bold green] Retrieval completed!")
        except Exception as e:
            progress.stop()
            console.print(f"[bold red]✗[/bold red] Error: {e}")
            import traceback
            traceback.print_exc()
            raise typer.Exit(code=1)

@app.command()
def segment(
    input_image: str = typer.Argument(..., help="待分割的输入图片路径"),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="输出可视化结果路径 (默认: test_rag/sam_output/result.png)"
    ),
    point: Optional[List[str]] = typer.Option(
        None, "--point", "-p", help="点提示: x y pos|neg (可重复多次)"
    ),
    box: Optional[List[int]] = typer.Option(
        None, "--box", "-b", help="框提示: x1 y1 x2 y2"
    ),
    model_size: str = typer.Option(
        "tiny", "--model", "-m", help="模型大小: tiny/small/base-plus/large"
    ),
    topk: int = typer.Option(
        5, "--topk", "-k", help="自动模式保留的掩码数量"
    ),
    min_mask_region_area: int = typer.Option(
        64,
        "--min-mask-region-area",
        help="AMG 后处理：移除小洞/小碎片（像素面积阈值，0 表示关闭）",
    ),
    pred_iou_thresh: float = typer.Option(
        0.8,
        "--pred-iou-thresh",
        help="AMG 过滤阈值：predicted IoU（更大更严格，减少烂 mask）",
    ),
    stability_score_thresh: float = typer.Option(
        0.9,
        "--stability-score-thresh",
        help="AMG 过滤阈值：stability score（更大更严格，减少不稳定 mask）",
    ),
    save_masks: bool = typer.Option(
        False, "--save-masks", help="保存单独的掩码文件"
    ),
    extract_objects: bool = typer.Option(
        False, "--extract-objects", help="提取对象为独立图片"
    ),
    crop: bool = typer.Option(
        False, "--crop", help="裁剪对象到边界框 (配合 --extract-objects 使用)"
    ),
    device: str = typer.Option(
        "cuda", "--device", "-d", help="运行设备 (cuda/cpu)"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="启用详细日志"
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="保存日志到文件"
    ),
):
    """
    🎯 使用 SAM2 (Segment Anything Model 2) 进行图像分割

    支持三种分割模式:
    - 自动分割 (默认): 自动检测并生成多个掩码
    - 点提示: 在前景/背景上点击指定点
    - 框提示: 绘制边界框

    默认输出到 test_rag/sam_output/ 目录,包含:
    - result.png: 彩色掩码可视化结果
    - masks/: 单独的掩码文件 (如果使用 --save-masks)
    - objects/: 提取的透明背景对象 (如果使用 --extract-objects)

    使用示例:
        # 自动分割
        mars segment photo.jpg

        # 点提示 (前景点)
        mars segment photo.jpg --point 320 240 pos

        # 多个点 (前景+背景)
        mars segment photo.jpg -p 320 240 pos -p 400 300 neg

        # 框提示
        mars segment photo.jpg --box 100 100 500 400

        # 保存掩码和提取对象
        mars segment photo.jpg --save-masks --extract-objects --crop
    """
    _setup_cli_logging(verbose=verbose, log_file=log_file)

    # 导入 SAM2 分割模块
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from sam2_segmentation import (
        load_image, parse_points, build_sam2_predictor,
        build_sam2_auto_generator, segment_with_points,
        segment_with_box, segment_automatic, visualize_masks,
        save_masks, extract_objects
    )
    import torch
    from PIL import Image

    console.print("[bold green]Mars 图像分割系统 (SAM2)[/bold green]")
    console.print(f"输入图片: {input_image}")

    # 设置输出路径
    output_dir = Path("test_rag/sam_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if output is None:
        output = str(output_dir / "result.png")
    
    masks_dir = str(output_dir / "masks") if save_masks else None
    objects_dir = str(output_dir / "objects") if extract_objects else None

    console.print(f"输出结果: {output}")
    if masks_dir:
        console.print(f"掩码目录: {masks_dir}")
    if objects_dir:
        console.print(f"对象目录: {objects_dir}")

    # 解析点提示参数
    points_list = []
    if point:
        try:
            # 展平嵌套列表 (多个 --point 选项)
            flat_points = [item for sublist in point for item in sublist] if isinstance(point[0], list) else point
            points_list = parse_points(flat_points)
            console.print(f"点提示: 共 {len(points_list)} 个点")
        except Exception as e:
            console.print(f"[bold red]✗[/bold red] 点提示格式错误: {e}")
            raise typer.Exit(code=1)

    # 执行分割任务
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        try:
            # 加载图片
            task = progress.add_task("加载图片...", total=None)
            image = load_image(input_image)
            console.print(f"图片大小: {image.shape[1]}x{image.shape[0]}")
            
            # 执行分割
            progress.update(task, description="执行分割...")
            masks = []
            
            with torch.inference_mode():
                if points_list:
                    # 点提示模式
                    predictor = build_sam2_predictor(model_size, device)
                    masks = segment_with_points(predictor, image, points_list)
                    console.print(f"点提示生成 {len(masks)} 个掩码")
                    
                elif box:
                    # 框提示模式
                    predictor = build_sam2_predictor(model_size, device)
                    masks = segment_with_box(predictor, image, box)
                    console.print(f"框提示生成 {len(masks)} 个掩码")
                    
                else:
                    # 自动模式
                    generator = build_sam2_auto_generator(
                        model_size,
                        device,
                        min_mask_region_area=min_mask_region_area,
                        pred_iou_thresh=pred_iou_thresh,
                        stability_score_thresh=stability_score_thresh,
                    )
                    masks = segment_automatic(generator, image, topk)
                    console.print(f"自动生成 {len(masks)} 个掩码")
            
            if len(masks) == 0:
                console.print("[yellow]警告: 未生成任何掩码[/yellow]")
                raise typer.Exit(code=0)
            
            # 可视化
            progress.update(task, description="生成可视化结果...")
            result = visualize_masks(image, masks, alpha=0.5)
            Image.fromarray(result).save(output)
            console.print(f"[green]✓[/green] 结果已保存: {output}")
            
            # 保存原始掩码
            if masks_dir:
                progress.update(task, description="保存掩码...")
                save_masks(masks, masks_dir)
            
            # 提取对象区域
            if objects_dir:
                progress.update(task, description="提取对象...")
                extract_objects(image, masks, objects_dir, crop=crop)
            
            progress.update(task, completed=True)
            console.print(
                f"[bold green]✓[/bold green] 分割完成: 生成 {len(masks)} 个掩码"
            )
            console.print(f"\n[dim]结果已保存到: {output_dir}[/dim]")
        except FileNotFoundError as e:
            progress.stop()
            console.print(f"[bold red]✗[/bold red] 文件未找到: {e}")
            raise typer.Exit(code=1)
        except Exception as e:
            progress.stop()
            console.print(f"[bold red]✗[/bold red] 错误: {e}")
            if verbose:
                import traceback
                console.print(traceback.format_exc())
            raise typer.Exit(code=1)

@app.command()
def version():
    """Show version information"""
    console.print("[bold]Mars[/bold] version 0.1.0")
    console.print("AIGC Motion Effects Generation")


@app.command(name="train-position")
def train_position_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory"
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file"
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_position",
    ),
    checkpoint_root_dir: str = typer.Option(
        str(get_path("checkpoint_root", "checkpoints/trajectory_models")),
        "--checkpoint-root-dir",
        help="Root directory containing the position model directory",
    ),
    checkpoint: Optional[str] = typer.Option(
        None, "--checkpoint", "-c",
        help="Resume from checkpoint"
    ),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    learning_rate: float = typer.Option(3e-4, "--lr", help="Learning rate"),
    training_mode: str = typer.Option(
        "ddpm", "--training-mode", help="Training mode: ddpm or flowmatch"
    ),
    text_encoder: str = typer.Option(
        str(get_config_value("training_text_encoder", "BAAI/bge-base-zh-v1.5")),
        "--text-encoder",
        help="Text encoder model id or local path",
    ),
    guide_scale: float = typer.Option(3.0, "--guide", "--cfg-scale", help="Default CFG guidance scale stored in config"),
    prompt_drop_rate: float = typer.Option(0.1, "--prompt-drop", "--cfg-dropout", help="Prompt dropout rate for CFG (0.0-0.5)"),
    smooth_lambda: float = typer.Option(0.0, "--smooth-lambda", help="Reserved smoothness regularization weight"),
    lr_scheduler_name: str = typer.Option(
        str(get_config_value("training_lr_scheduler", "cosine")),
        "--lr-scheduler",
        help="Learning-rate scheduler name",
    ),
    lr_warmup_steps: int = typer.Option(
        int(get_config_value("training_lr_warmup_steps", 500)),
        "--lr-warmup-steps",
        help="Learning-rate warmup steps",
    ),
    max_grad_norm: float = typer.Option(
        float(get_config_value("training_max_grad_norm", 1.0)),
        "--max-grad-norm",
        help="Gradient clipping max norm",
    ),
    min_snr_gamma: float = typer.Option(
        float(get_config_value("training_min_snr_gamma", 5.0)),
        "--min-snr-gamma",
        help="Min-SNR gamma for DDPM loss weighting; ignored by flowmatch",
    ),
    gradient_checkpointing: bool = typer.Option(
        bool(get_config_value("training_gradient_checkpointing", False)),
        "--gradient-checkpointing/--no-gradient-checkpointing",
        help="Enable gradient checkpointing",
    ),
    use_ema: bool = typer.Option(
        bool(get_config_value("training_use_ema", False)),
        "--use-ema/--no-use-ema",
        help="Enable EMA weights during training",
    ),
    ema_decay: float = typer.Option(
        float(get_config_value("training_ema_decay", 0.9999)),
        "--ema-decay",
        help="EMA decay",
    ),
    use_cfg: bool = typer.Option(True, "--use-cfg/--no-use-cfg", help="Enable classifier-free guidance during training"),
    device: str = typer.Option("cuda", "--device", "-d", help="Device to run on (cuda/cpu)"),
    resume: bool = typer.Option(False, "--resume", help="Resume training"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """
    🎯 Train position dimension DiT model (3 channels: x, y, z)
    
    Examples:
        mars train-position
        
        mars train-position --batch-size 64 --epochs 200 --verbose
        
        mars train-position --checkpoint checkpoints/trajectory_models/position/checkpoint-last --resume
    """
    _setup_cli_logging(verbose=verbose)
    _run_dimension_training_cmd(
        name="position",
        trainer_module="src.trainers.train_position",
        trainer_attr="run_position_training",
        success_label="Position trajectory training completed",
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_root_dir=data_root_dir,
        checkpoint_root_dir=checkpoint_root_dir,
        checkpoint=checkpoint,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        training_mode=training_mode,
        text_encoder=text_encoder,
        guide_scale=guide_scale,
        prompt_drop_rate=prompt_drop_rate,
        smooth_lambda=smooth_lambda,
        lr_scheduler_name=lr_scheduler_name,
        lr_warmup_steps=lr_warmup_steps,
        max_grad_norm=max_grad_norm,
        min_snr_gamma=min_snr_gamma,
        gradient_checkpointing=gradient_checkpointing,
        use_ema=use_ema,
        ema_decay=ema_decay,
        use_cfg=use_cfg,
        resume=resume,
        device=device,
    )


@app.command(name="infer-position")
def infer_position_cmd(
    prompts: List[str] = typer.Argument(
        ..., help="Position description prompts (supports multiple)"
    ),
    checkpoint: str = typer.Option(
        str(get_path("position_checkpoint", "checkpoints/trajectory_models/position")),
        "--checkpoint", "-c",
        help="Position model checkpoint path"
    ),
    output: str = typer.Option(
        str(get_path("position_output", "outputs/position/position_result.pt")),
        "--output", "-o",
        help="Output .pt file path"
    ),
    data_dir: str = typer.Option(
        str(get_path("position_data", "data/prepared_position")),
        "--data-dir",
        help="Position data directory for normalization"
    ),
    guide_scale: float = typer.Option(
        3.0, "--guide", "--cfg-scale", "-g",
        min=0.0, max=5.0,
        help="CFG guidance weight"
    ),
    scheduler: Optional[str] = typer.Option(
        None,
        "--scheduler",
        help="Inference scheduler: ddpm, ddim, dpm_solver, flow_euler, flow_heun",
    ),
    num_steps: int = typer.Option(
        50, "--num-steps",
        help="Number of inference steps"
    ),
    device: str = typer.Option(
        "cuda", "--device", "-d",
        help="Device (cuda/cpu)"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Verbose logging"
    ),
    use_smoothing: bool = typer.Option(
        False, "--use-smoothing",
        help="Apply Gaussian smoothing post-processing"
    ),
):
    """
    🚀 Generate position trajectories (x, y, z)
    
    Examples:
        mars infer-position "向右移动" "向上跳跃" -o outputs/pos.pt
        
        mars infer-position "圆周运动" --guide 2.5 --verbose
        
        mars infer-position "上下移动" "左右移动" --checkpoint checkpoints/trajectory_models/position
    """
    _setup_cli_logging(verbose=verbose)
    _run_dimension_inference_cmd(
        inference_module="src.inference.infer_position",
        inference_attr="run_position_inference",
        success_label="Position trajectories generated",
        prompts=prompts,
        checkpoint=checkpoint,
        output=output,
        data_dir=data_dir,
        scheduler=scheduler,
        guide_scale=guide_scale,
        num_steps=num_steps,
        device=device,
        use_smoothing=use_smoothing,
    )


@app.command(name="preprocess-position")
def preprocess_position_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory"
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file"
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_position",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Verbose logging"
    ),
):
    """
    📦 Preprocess position dimension data
    
    Extract position (x,y,z) from JSON keyframes and match with position prompts.
    
    Examples:
        mars preprocess-position
        
        mars preprocess-position --data-root-dir data --verbose
    """
    # Setup logging
    _setup_cli_logging(verbose=verbose)
    save_dir = _dimension_data_dir("position", data_root_dir=data_root_dir)

    from src.datasets.position_dataset import PositionDataset
    _run_dimension_preprocess(
        dataset_cls=PositionDataset,
        dimension_name="position",
        channels=3,
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        save_dir=save_dir,
    )



@app.command(name="train-size")
def train_size_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_size",
    ),
    checkpoint_root_dir: str = typer.Option(
        str(get_path("checkpoint_root", "checkpoints/trajectory_models")),
        "--checkpoint-root-dir",
        help="Root directory containing the size model directory",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        "-c",
        help="Resume from size checkpoint",
    ),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    learning_rate: float = typer.Option(3e-4, "--lr", help="Learning rate"),
    training_mode: str = typer.Option(
        "ddpm", "--training-mode", help="Training mode: ddpm or flowmatch"
    ),
    text_encoder: str = typer.Option(
        str(get_config_value("training_text_encoder", "BAAI/bge-base-zh-v1.5")),
        "--text-encoder",
        help="Text encoder model id or local path",
    ),
    guide_scale: float = typer.Option(3.0, "--guide", "--cfg-scale", help="Default CFG guidance scale stored in config"),
    prompt_drop_rate: float = typer.Option(
        0.1,
        "--prompt-drop",
        "--cfg-dropout",
        help="Prompt dropout rate for CFG (0.0-0.5)",
    ),
    smooth_lambda: float = typer.Option(
        0.0,
        "--smooth-lambda",
        help="Reserved smoothness regularization weight",
    ),
    lr_scheduler_name: str = typer.Option(
        str(get_config_value("training_lr_scheduler", "cosine")),
        "--lr-scheduler",
        help="Learning-rate scheduler name",
    ),
    lr_warmup_steps: int = typer.Option(
        int(get_config_value("training_lr_warmup_steps", 500)),
        "--lr-warmup-steps",
        help="Learning-rate warmup steps",
    ),
    max_grad_norm: float = typer.Option(
        float(get_config_value("training_max_grad_norm", 1.0)),
        "--max-grad-norm",
        help="Gradient clipping max norm",
    ),
    min_snr_gamma: float = typer.Option(
        float(get_config_value("training_min_snr_gamma", 5.0)),
        "--min-snr-gamma",
        help="Min-SNR gamma for DDPM loss weighting; ignored by flowmatch",
    ),
    gradient_checkpointing: bool = typer.Option(
        bool(get_config_value("training_gradient_checkpointing", False)),
        "--gradient-checkpointing/--no-gradient-checkpointing",
        help="Enable gradient checkpointing",
    ),
    use_ema: bool = typer.Option(
        bool(get_config_value("training_use_ema", False)),
        "--use-ema/--no-use-ema",
        help="Enable EMA weights during training",
    ),
    ema_decay: float = typer.Option(
        float(get_config_value("training_ema_decay", 0.9999)),
        "--ema-decay",
        help="EMA decay",
    ),
    use_cfg: bool = typer.Option(
        True,
        "--use-cfg/--no-use-cfg",
        help="Enable classifier-free guidance during training",
    ),
    device: str = typer.Option("cuda", "--device", "-d", help="Device to run on (cuda/cpu)"),
    resume: bool = typer.Option(False, "--resume", help="Resume training"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """🎯 Train size dimension DiT model (3 channels: sx, sy, sz)."""

    _setup_cli_logging(verbose=verbose)
    _run_dimension_training_cmd(
        name="size",
        trainer_module="src.trainers.train_size",
        trainer_attr="run_size_training",
        success_label="Size trajectory training completed",
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_root_dir=data_root_dir,
        checkpoint_root_dir=checkpoint_root_dir,
        checkpoint=checkpoint,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        training_mode=training_mode,
        text_encoder=text_encoder,
        guide_scale=guide_scale,
        prompt_drop_rate=prompt_drop_rate,
        smooth_lambda=smooth_lambda,
        lr_scheduler_name=lr_scheduler_name,
        lr_warmup_steps=lr_warmup_steps,
        max_grad_norm=max_grad_norm,
        min_snr_gamma=min_snr_gamma,
        gradient_checkpointing=gradient_checkpointing,
        use_ema=use_ema,
        ema_decay=ema_decay,
        use_cfg=use_cfg,
        resume=resume,
        device=device,
    )


@app.command(name="infer-size")
def infer_size_cmd(
    prompts: List[str] = typer.Argument(
        ..., help="Size description prompts (supports multiple)",
    ),
    checkpoint: str = typer.Option(
        str(get_path("size_checkpoint", "checkpoints/trajectory_models/size")),
        "--checkpoint",
        "-c",
        help="Size model checkpoint path",
    ),
    output: str = typer.Option(
        str(get_path("size_output", "outputs/size/size_result.pt")),
        "--output",
        "-o",
        help="Output .pt file path for size",
    ),
    data_dir: str = typer.Option(
        str(get_path("size_data", "data/prepared_size")),
        "--data-dir",
        help="Size data directory for normalization",
    ),
    guide_scale: float = typer.Option(
        3.0,
        "--guide",
        "--cfg-scale",
        "-g",
        min=0.0,
        max=5.0,
        help="CFG guidance weight",
    ),
    scheduler: Optional[str] = typer.Option(
        None,
        "--scheduler",
        help="Inference scheduler: ddpm, ddim, dpm_solver, flow_euler, flow_heun",
    ),
    num_steps: int = typer.Option(
        50,
        "--num-steps",
        help="Number of inference steps",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        "-d",
        help="Device (cuda/cpu)",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose logging",
    ),
    use_smoothing: bool = typer.Option(
        False,
        "--use-smoothing",
        help="Apply Gaussian smoothing post-processing",
    ),
):
    """🚀 Generate size trajectories (sx, sy, sz)."""

    _setup_cli_logging(verbose=verbose)
    _run_dimension_inference_cmd(
        inference_module="src.inference.infer_size",
        inference_attr="run_size_inference",
        success_label="Size trajectories generated",
        prompts=prompts,
        checkpoint=checkpoint,
        output=output,
        data_dir=data_dir,
        scheduler=scheduler,
        guide_scale=guide_scale,
        num_steps=num_steps,
        device=device,
        use_smoothing=use_smoothing,
    )


@app.command(name="preprocess-size")
def preprocess_size_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_size",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose logging",
    ),
):
    """📦 Preprocess size dimension data。

    Extract size (sx, sy, sz) from JSON keyframes and match with size prompts.
    """

    _setup_cli_logging(verbose=verbose)
    save_dir = _dimension_data_dir("size", data_root_dir=data_root_dir)

    from src.datasets.size_dataset import SizeDataset
    _run_dimension_preprocess(
        dataset_cls=SizeDataset,
        dimension_name="size",
        channels=3,
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        save_dir=save_dir,
    )


@app.command(name="train-rotation")
def train_rotation_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_rotation",
    ),
    checkpoint_root_dir: str = typer.Option(
        str(get_path("checkpoint_root", "checkpoints/trajectory_models")),
        "--checkpoint-root-dir",
        help="Root directory containing the rotation model directory",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        "-c",
        help="Resume from rotation checkpoint",
    ),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    learning_rate: float = typer.Option(3e-4, "--lr", help="Learning rate"),
    training_mode: str = typer.Option(
        "ddpm", "--training-mode", help="Training mode: ddpm or flowmatch"
    ),
    text_encoder: str = typer.Option(
        str(get_config_value("training_text_encoder", "BAAI/bge-base-zh-v1.5")),
        "--text-encoder",
        help="Text encoder model id or local path",
    ),
    guide_scale: float = typer.Option(3.0, "--guide", "--cfg-scale", help="Default CFG guidance scale stored in config"),
    prompt_drop_rate: float = typer.Option(
        0.1,
        "--prompt-drop",
        "--cfg-dropout",
        help="Prompt dropout rate for CFG (0.0-0.5)",
    ),
    smooth_lambda: float = typer.Option(
        0.0,
        "--smooth-lambda",
        help="Reserved smoothness regularization weight",
    ),
    lr_scheduler_name: str = typer.Option(
        str(get_config_value("training_lr_scheduler", "cosine")),
        "--lr-scheduler",
        help="Learning-rate scheduler name",
    ),
    lr_warmup_steps: int = typer.Option(
        int(get_config_value("training_lr_warmup_steps", 500)),
        "--lr-warmup-steps",
        help="Learning-rate warmup steps",
    ),
    max_grad_norm: float = typer.Option(
        float(get_config_value("training_max_grad_norm", 1.0)),
        "--max-grad-norm",
        help="Gradient clipping max norm",
    ),
    min_snr_gamma: float = typer.Option(
        float(get_config_value("training_min_snr_gamma", 5.0)),
        "--min-snr-gamma",
        help="Min-SNR gamma for DDPM loss weighting; ignored by flowmatch",
    ),
    gradient_checkpointing: bool = typer.Option(
        bool(get_config_value("training_gradient_checkpointing", False)),
        "--gradient-checkpointing/--no-gradient-checkpointing",
        help="Enable gradient checkpointing",
    ),
    use_ema: bool = typer.Option(
        bool(get_config_value("training_use_ema", False)),
        "--use-ema/--no-use-ema",
        help="Enable EMA weights during training",
    ),
    ema_decay: float = typer.Option(
        float(get_config_value("training_ema_decay", 0.9999)),
        "--ema-decay",
        help="EMA decay",
    ),
    use_cfg: bool = typer.Option(
        True,
        "--use-cfg/--no-use-cfg",
        help="Enable classifier-free guidance during training",
    ),
    device: str = typer.Option("cuda", "--device", "-d", help="Device to run on (cuda/cpu)"),
    resume: bool = typer.Option(False, "--resume", help="Resume training"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """🎯 Train rotation dimension DiT model (1 channel: rz)."""

    _setup_cli_logging(verbose=verbose)
    _run_dimension_training_cmd(
        name="rotation",
        trainer_module="src.trainers.train_rotation",
        trainer_attr="run_rotation_training",
        success_label="Rotation trajectory training completed",
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_root_dir=data_root_dir,
        checkpoint_root_dir=checkpoint_root_dir,
        checkpoint=checkpoint,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        training_mode=training_mode,
        text_encoder=text_encoder,
        guide_scale=guide_scale,
        prompt_drop_rate=prompt_drop_rate,
        smooth_lambda=smooth_lambda,
        lr_scheduler_name=lr_scheduler_name,
        lr_warmup_steps=lr_warmup_steps,
        max_grad_norm=max_grad_norm,
        min_snr_gamma=min_snr_gamma,
        gradient_checkpointing=gradient_checkpointing,
        use_ema=use_ema,
        ema_decay=ema_decay,
        use_cfg=use_cfg,
        resume=resume,
        device=device,
    )


@app.command(name="infer-rotation")
def infer_rotation_cmd(
    prompts: List[str] = typer.Argument(
        ..., help="Rotation description prompts (supports multiple)",
    ),
    checkpoint: str = typer.Option(
        str(get_path("rotation_checkpoint", "checkpoints/trajectory_models/rotation")),
        "--checkpoint",
        "-c",
        help="Rotation model checkpoint path",
    ),
    output: str = typer.Option(
        str(get_path("rotation_output", "outputs/rotation/rotation_result.pt")),
        "--output",
        "-o",
        help="Output .pt file path for rotation",
    ),
    data_dir: str = typer.Option(
        str(get_path("rotation_data", "data/prepared_rotation")),
        "--data-dir",
        help="Rotation data directory for normalization",
    ),
    guide_scale: float = typer.Option(
        3.0,
        "--guide",
        "--cfg-scale",
        "-g",
        min=0.0,
        max=5.0,
        help="CFG guidance weight",
    ),
    scheduler: Optional[str] = typer.Option(
        None,
        "--scheduler",
        help="Inference scheduler: ddpm, ddim, dpm_solver, flow_euler, flow_heun",
    ),
    num_steps: int = typer.Option(
        50,
        "--num-steps",
        help="Number of inference steps",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        "-d",
        help="Device (cuda/cpu)",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose logging",
    ),
    use_smoothing: bool = typer.Option(
        False,
        "--use-smoothing",
        help="Apply Gaussian smoothing post-processing",
    ),
):
    """🚀 Generate rotation trajectories (rz)."""

    _setup_cli_logging(verbose=verbose)
    _run_dimension_inference_cmd(
        inference_module="src.inference.infer_rotation",
        inference_attr="run_rotation_inference",
        success_label="Rotation trajectories generated",
        prompts=prompts,
        checkpoint=checkpoint,
        output=output,
        data_dir=data_dir,
        scheduler=scheduler,
        guide_scale=guide_scale,
        num_steps=num_steps,
        device=device,
        use_smoothing=use_smoothing,
    )


@app.command(name="preprocess-rotation")
def preprocess_rotation_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_rotation",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose logging",
    ),
):
    """📦 Preprocess rotation dimension data。

    Extract rotation_z (rz) from JSON keyframes and match with rotation prompts.
    """

    _setup_cli_logging(verbose=verbose)
    save_dir = _dimension_data_dir("rotation", data_root_dir=data_root_dir)

    from src.datasets.rotation_dataset import RotationDataset
    _run_dimension_preprocess(
        dataset_cls=RotationDataset,
        dimension_name="rotation",
        channels=1,
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        save_dir=save_dir,
    )


@app.command(name="train-opacity")
def train_opacity_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_opacity",
    ),
    checkpoint_root_dir: str = typer.Option(
        str(get_path("checkpoint_root", "checkpoints/trajectory_models")),
        "--checkpoint-root-dir",
        help="Root directory containing the opacity model directory",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        "-c",
        help="Resume from opacity checkpoint",
    ),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    learning_rate: float = typer.Option(3e-4, "--lr", help="Learning rate"),
    training_mode: str = typer.Option(
        "ddpm", "--training-mode", help="Training mode: ddpm or flowmatch"
    ),
    text_encoder: str = typer.Option(
        str(get_config_value("training_text_encoder", "BAAI/bge-base-zh-v1.5")),
        "--text-encoder",
        help="Text encoder model id or local path",
    ),
    guide_scale: float = typer.Option(3.0, "--guide", "--cfg-scale", help="Default CFG guidance scale stored in config"),
    prompt_drop_rate: float = typer.Option(
        0.1,
        "--prompt-drop",
        "--cfg-dropout",
        help="Prompt dropout rate for CFG (0.0-0.5)",
    ),
    smooth_lambda: float = typer.Option(
        0.0,
        "--smooth-lambda",
        help="Reserved smoothness regularization weight",
    ),
    lr_scheduler_name: str = typer.Option(
        str(get_config_value("training_lr_scheduler", "cosine")),
        "--lr-scheduler",
        help="Learning-rate scheduler name",
    ),
    lr_warmup_steps: int = typer.Option(
        int(get_config_value("training_lr_warmup_steps", 500)),
        "--lr-warmup-steps",
        help="Learning-rate warmup steps",
    ),
    max_grad_norm: float = typer.Option(
        float(get_config_value("training_max_grad_norm", 1.0)),
        "--max-grad-norm",
        help="Gradient clipping max norm",
    ),
    min_snr_gamma: float = typer.Option(
        float(get_config_value("training_min_snr_gamma", 5.0)),
        "--min-snr-gamma",
        help="Min-SNR gamma for DDPM loss weighting; ignored by flowmatch",
    ),
    gradient_checkpointing: bool = typer.Option(
        bool(get_config_value("training_gradient_checkpointing", False)),
        "--gradient-checkpointing/--no-gradient-checkpointing",
        help="Enable gradient checkpointing",
    ),
    use_ema: bool = typer.Option(
        bool(get_config_value("training_use_ema", False)),
        "--use-ema/--no-use-ema",
        help="Enable EMA weights during training",
    ),
    ema_decay: float = typer.Option(
        float(get_config_value("training_ema_decay", 0.9999)),
        "--ema-decay",
        help="EMA decay",
    ),
    use_cfg: bool = typer.Option(
        True,
        "--use-cfg/--no-use-cfg",
        help="Enable classifier-free guidance during training",
    ),
    device: str = typer.Option("cuda", "--device", "-d", help="Device to run on (cuda/cpu)"),
    resume: bool = typer.Option(False, "--resume", help="Resume training"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """🎯 Train opacity dimension DiT model (1 channel: alpha)."""

    _setup_cli_logging(verbose=verbose)
    _run_dimension_training_cmd(
        name="opacity",
        trainer_module="src.trainers.train_opacity",
        trainer_attr="run_opacity_training",
        success_label="Opacity trajectory training completed",
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        data_root_dir=data_root_dir,
        checkpoint_root_dir=checkpoint_root_dir,
        checkpoint=checkpoint,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        training_mode=training_mode,
        text_encoder=text_encoder,
        guide_scale=guide_scale,
        prompt_drop_rate=prompt_drop_rate,
        smooth_lambda=smooth_lambda,
        lr_scheduler_name=lr_scheduler_name,
        lr_warmup_steps=lr_warmup_steps,
        max_grad_norm=max_grad_norm,
        min_snr_gamma=min_snr_gamma,
        gradient_checkpointing=gradient_checkpointing,
        use_ema=use_ema,
        ema_decay=ema_decay,
        use_cfg=use_cfg,
        resume=resume,
        device=device,
    )


@app.command(name="infer-opacity")
def infer_opacity_cmd(
    prompts: List[str] = typer.Argument(
        ..., help="Opacity description prompts (supports multiple)",
    ),
    checkpoint: str = typer.Option(
        str(get_path("opacity_checkpoint", "checkpoints/trajectory_models/opacity")),
        "--checkpoint",
        "-c",
        help="Opacity model checkpoint path",
    ),
    output: str = typer.Option(
        str(get_path("opacity_output", "outputs/opacity/opacity_result.pt")),
        "--output",
        "-o",
        help="Output .pt file path for opacity",
    ),
    data_dir: str = typer.Option(
        str(get_path("opacity_data", "data/prepared_opacity")),
        "--data-dir",
        help="Opacity data directory for normalization",
    ),
    guide_scale: float = typer.Option(
        3.0,
        "--guide",
        "--cfg-scale",
        "-g",
        min=0.0,
        max=5.0,
        help="CFG guidance weight",
    ),
    scheduler: Optional[str] = typer.Option(
        None,
        "--scheduler",
        help="Inference scheduler: ddpm, ddim, dpm_solver, flow_euler, flow_heun",
    ),
    num_steps: int = typer.Option(
        50,
        "--num-steps",
        help="Number of inference steps",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        "-d",
        help="Device (cuda/cpu)",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose logging",
    ),
    use_smoothing: bool = typer.Option(
        False,
        "--use-smoothing",
        help="Apply Gaussian smoothing post-processing",
    ),
):
    """🚀 Generate opacity trajectories (alpha)."""

    _setup_cli_logging(verbose=verbose)
    _run_dimension_inference_cmd(
        inference_module="src.inference.infer_opacity",
        inference_attr="run_opacity_inference",
        success_label="Opacity trajectories generated",
        prompts=prompts,
        checkpoint=checkpoint,
        output=output,
        data_dir=data_dir,
        scheduler=scheduler,
        guide_scale=guide_scale,
        num_steps=num_steps,
        device=device,
        use_smoothing=use_smoothing,
    )


@app.command(name="preprocess-opacity")
def preprocess_opacity_cmd(
    json_dir: str = typer.Option(
        str(get_path("keyframes_json", "data/dataset/keyframe")),
        "--json-dir",
        help="JSON keyframes directory",
    ),
    dimension_csv: str = typer.Option(
        str(get_path("dimensions_csv", "data/dataset/prompts/img_prompt_dimensions.csv")),
        "--dimension-csv",
        help="Dimension split CSV file",
    ),
    data_root_dir: str = typer.Option(
        str(get_path("prepared_data_root", "data")),
        "--data-root-dir",
        help="Root directory containing prepared_opacity",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose logging",
    ),
):
    """📦 Preprocess opacity dimension data。

    Extract opacity (alpha) from JSON keyframes and match with opacity prompts.
    """

    _setup_cli_logging(verbose=verbose)
    save_dir = _dimension_data_dir("opacity", data_root_dir=data_root_dir)

    from src.datasets.opacity_dataset import OpacityDataset
    _run_dimension_preprocess(
        dataset_cls=OpacityDataset,
        dimension_name="opacity",
        channels=1,
        json_dir=json_dir,
        dimension_csv=dimension_csv,
        save_dir=save_dir,
    )


@app.command(name="smooth-position")
def smooth_position_cmd(
    input_path: str = typer.Option(
        str(get_path("position_output", "outputs/position/position_result.pt")),
        "--input",
        help="输入的 .pt 轨迹文件",
    ),
    output_path: str = typer.Option(
        str(get_path("position_output", "outputs/position/position_result.pt").with_name("position_result_smooth.pt")),
        "--output",
        help="平滑后输出 .pt 文件",
    ),
    method: str = typer.Option(
        "savgol", "--method", help="平滑方法：savgol 或 ma(移动平均)"
    ),
    window: int = typer.Option(
        9, "--window", help="窗口长度(奇数，建议 7/9/11)"
    ),
    order: int = typer.Option(
        3, "--order", help="多项式阶数(仅 savgol 使用，建议 2/3)"
    ),
    channels: int = typer.Option(
        2, "--channels", help="平滑的通道数，默认前两个通道(X,Y)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="详细日志"),
):
    """
    🧹 对位置轨迹进行后处理平滑，减少随时间的不规则抖动。

    支持两种方法：
    - savgol: Savitzky–Golay 滤波(需安装 SciPy)，保留趋势同时抑制噪声
    - ma: 移动平均，稳健简单

    输入/输出为 .pt 文件：
    - 支持 (60, C) 或 (N, 60, C) 张量；若为字典/列表会做合理解析
    - 默认只平滑前两个通道(X,Y)，可通过 --channels 调整
    """
    _setup_cli_logging(verbose=verbose)
    console.print("[bold green]Position Trajectory Smoothing[/bold green]")
    console.print(f"Input: {input_path}")
    console.print(f"Output: {output_path}")
    console.print(f"Method: {method}, window={window}, order={order}")

    def _load_tensor(path: str) -> torch.Tensor:
        obj = torch.load(path, map_location="cpu")
        # 兼容字典/列表
        if isinstance(obj, dict):
            for key in ["trajectories", "traj", "data", "result"]:
                if key in obj:
                    obj = obj[key]
                    break
        if isinstance(obj, list):
            if len(obj) == 0:
                raise ValueError("输入列表为空")
            obj = obj
        t = torch.as_tensor(obj)
        if t.ndim == 2:
            # (60, C)
            return t
        elif t.ndim == 3:
            # (N, 60, C)
            return t
        else:
            raise ValueError(f"不支持的张量形状: {tuple(t.shape)}")

    def _smooth_series(arr: np.ndarray) -> np.ndarray:
        if method.lower() == "savgol":
            try:
                from scipy.signal import savgol_filter  # type: ignore
            except Exception as e:
                raise RuntimeError(
                    f"SciPy 不可用或与当前 NumPy 不兼容，无法使用 savgol：{e}；请改用 --method ma"
                ) from e
            # window 必须为奇数且 >= order+2
            w = window if window % 2 == 1 else window + 1
            w = max(w, order + 3)
            return savgol_filter(arr, window_length=w, polyorder=order)
        elif method.lower() == "ma":
            w = max(1, window)
            # NOTE: np.convolve(mode="same") uses implicit zero-padding at boundaries,
            # which can bias the first/last frames toward 0 (e.g., "tail returns to origin").
            # Use edge/replicate padding to preserve boundary values.
            kernel = np.ones(w, dtype=np.float64) / w
            # Asymmetric padding keeps output length == len(arr) for both odd/even w.
            pad_left = (w - 1) // 2
            pad_right = w // 2
            arr64 = arr.astype(np.float64, copy=False)
            if pad_left > 0 or pad_right > 0:
                arr_padded = np.pad(arr64, (pad_left, pad_right), mode="edge")
                out = np.convolve(arr_padded, kernel, mode="valid")
            else:
                out = np.convolve(arr64, kernel, mode="valid")
            return out.astype(arr.dtype, copy=False)
        else:
            raise ValueError("method 仅支持 savgol 或 ma")

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        task = progress.add_task("Loading tensor...", total=None)
        try:
            t = _load_tensor(input_path)
            progress.update(task, description="Smoothing trajectories...")

            if t.ndim == 2:
                # (60, C)
                C = t.shape[1]
                ch = min(channels, C)
                arr = t.numpy().copy()
                for i in range(ch):
                    arr[:, i] = _smooth_series(arr[:, i])
                t_s = torch.from_numpy(arr)
            else:
                # (N, 60, C)
                N, T, C = t.shape
                ch = min(channels, C)
                arr = t.numpy().copy()
                for n in range(N):
                    for i in range(ch):
                        arr[n, :, i] = _smooth_series(arr[n, :, i])
                t_s = torch.from_numpy(arr)

            progress.update(task, description="Saving output...")
            torch.save(t_s, output_path)
            progress.update(task, completed=True)
            console.print("[bold green]✓[/bold green] 平滑完成！")
            console.print(f"已保存到: {output_path}")
        except Exception as e:
            progress.stop()
            console.print(f"[bold red]✗[/bold red] 错误: {e}")
            raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
