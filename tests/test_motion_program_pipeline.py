import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GITHUB_TOKEN", "test-token")

from src.motion_program.compiler import compile_keyframe_json_to_program
from src.motion_program.dataset import preprocess_motion_program_dataset
from src.motion_program.infer import run_motion_program_inference
from src.motion_program.model import MotionProgramPredictor, save_motion_program_checkpoint
from src.motion_program.renderer import build_keyframe_json_from_program, render_program_to_fused_trajectory
from src.motion_program.schema import FRAME_COUNT, MAX_EVENT_SLOTS, MotionEvent, MotionProgram, build_default_base_state
from src.motion_program.train import run_motion_program_training


def _make_program(event: MotionEvent) -> MotionProgram:
    return MotionProgram(
        version="v2",
        width=400,
        height=400,
        time=2.0,
        frame_count=FRAME_COUNT,
        name="test_program",
        base_state=build_default_base_state(image_path="layer.png"),
        events=[event],
    )


def _make_sprite_layer(*, image_name: str, frame_count: int = FRAME_COUNT) -> dict:
    position = [[float(i) / max(1, frame_count - 1), 0.0, 0.0] for i in range(frame_count)]
    size = [[1.0 + 0.25 * float(i) / max(1, frame_count - 1), 1.0, 1.0] for i in range(frame_count)]
    rotation = [[0.0, 0.0, float(i)] for i in range(frame_count)]
    opacity = [1.0 for _ in range(frame_count)]
    return {
        "type": "sprite",
        "data": {
            "position": position,
            "size": size,
            "rotation": rotation,
            "opacity": opacity,
            "visible": [1] * frame_count,
        },
        "anchor": [0.5, 0.5],
        "img": image_name,
        "name": Path(image_name).stem,
        "id": "0",
    }


def _write_prompt_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.write_text(
        "编号,原始描述,位置,大小,旋转,透明度\n"
        + "".join(f"{image},{prompt},,,,\n" for image, prompt in rows),
        encoding="utf-8",
    )


def _write_motion_program_training_data(path: Path) -> None:
    active = torch.zeros((2, MAX_EVENT_SLOTS), dtype=torch.float32)
    active[:, 0] = 1.0
    channel = torch.zeros((2, MAX_EVENT_SLOTS), dtype=torch.long)
    primitive = torch.zeros((2, MAX_EVENT_SLOTS), dtype=torch.long)
    time = torch.zeros((2, MAX_EVENT_SLOTS, 2), dtype=torch.float32)
    time[:, 0, 1] = 1.0
    vec_a = torch.zeros((2, MAX_EVENT_SLOTS, 3), dtype=torch.float32)
    vec_b = torch.zeros((2, MAX_EVENT_SLOTS, 3), dtype=torch.float32)
    vec_b[0, 0] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    vec_b[1, 0] = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    scalars = torch.zeros((2, MAX_EVENT_SLOTS, 2), dtype=torch.float32)
    torch.save(
        {
            "active": active,
            "channel": channel,
            "primitive": primitive,
            "time": time,
            "vec_a": vec_a,
            "vec_b": vec_b,
            "scalars": scalars,
        },
        path / "motion_program_targets.pt",
    )
    (path / "prompts_motion_program.csv").write_text(
        "img_name,prompt\nsample_a.json,向右移动\nsample_b.json,向上移动\n",
        encoding="utf-8",
    )


def test_preprocess_motion_program_dataset_reads_raw_multilayer_json(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    prompt_csv = tmp_path / "prompts.csv"
    output_dir = tmp_path / "prepared_motion_program"

    valid_payload = {
        "width": 400,
        "height": 400,
        "time": 2.0,
        "name": "valid",
        "layers": [
            _make_sprite_layer(image_name="valid_layer.png"),
            {"type": "null", "data": {"position": [[0.0, 0.0, 0.0]] * FRAME_COUNT}},
        ],
    }
    missing_prompt_payload = {
        "width": 400,
        "height": 400,
        "time": 2.0,
        "name": "missing_prompt",
        "layers": [_make_sprite_layer(image_name="missing_prompt.png")],
    }
    short_frames_payload = {
        "width": 400,
        "height": 400,
        "time": 2.0,
        "name": "short",
        "layers": [_make_sprite_layer(image_name="short_frames.png", frame_count=12)],
    }

    (raw_dir / "valid.json").write_text(json.dumps(valid_payload), encoding="utf-8")
    (raw_dir / "missing_prompt.json").write_text(json.dumps(missing_prompt_payload), encoding="utf-8")
    (raw_dir / "short_frames.json").write_text(json.dumps(short_frames_payload), encoding="utf-8")
    (raw_dir / "bad.json").write_text("{not json", encoding="utf-8")
    (raw_dir / "empty.json").write_text("", encoding="utf-8")
    _write_prompt_csv(
        prompt_csv,
        [
            ("valid_layer.png", "向右移动并放大"),
            ("short_frames.png", "帧数不够的样本"),
        ],
    )

    summary = preprocess_motion_program_dataset(
        json_dir=str(raw_dir),
        dimension_csv=str(prompt_csv),
        save_dir=str(output_dir),
    )

    assert summary["source_json_count"] == 5
    assert summary["source_sprite_layers"] == 3
    assert summary["valid_programs"] == 1
    assert summary["skipped_non_sprite_layers"] == 1
    assert summary["skipped_missing_prompt"] == 1
    assert summary["skipped_short_frames"] == 1
    assert summary["skipped_bad_json"] == 1
    assert summary["skipped_empty_files"] == 1
    assert (output_dir / "programs" / "valid_layer.json").exists()
    targets = torch.load(output_dir / "motion_program_targets.pt", map_location="cpu")
    assert targets["active"].shape[0] == 1
    prompts_csv = (output_dir / "prompts_motion_program.csv").read_text(encoding="utf-8")
    assert "valid_layer.json" in prompts_csv


def test_motion_program_primitives_round_trip() -> None:
    cases = [
        (
            "hold",
            MotionEvent(True, "position", "hold", 0, FRAME_COUNT - 1, vec_a=[1.5, -2.0, 0.0]),
        ),
        (
            "linear",
            MotionEvent(True, "position", "linear", 0, FRAME_COUNT - 1, vec_a=[0.0, 0.0, 0.0], vec_b=[2.0, -1.0, 0.0]),
        ),
        (
            "ease_in_out",
            MotionEvent(True, "size", "ease_in_out", 0, FRAME_COUNT - 1, vec_a=[1.0, 1.0, 1.0], vec_b=[1.8, 0.6, 1.0]),
        ),
        (
            "blink",
            MotionEvent(True, "opacity", "blink", 0, FRAME_COUNT - 1, vec_a=[4.0, 0.5, 0.0], scalar_a=0.0, scalar_b=1.0),
        ),
        (
            "oscillate",
            MotionEvent(True, "rotation", "oscillate", 0, FRAME_COUNT - 1, vec_a=[4.0, 0.0, 0.0], scalar_a=15.0, scalar_b=30.0),
        ),
    ]

    for expected_primitive, event in cases:
        program = _make_program(event)
        keyframe_json = build_keyframe_json_from_program(program)
        compiled = compile_keyframe_json_to_program(keyframe_json)
        trajectory = render_program_to_fused_trajectory(compiled)

        assert trajectory.shape == (1, FRAME_COUNT, 10)
        assert torch.all(trajectory[:, :, 3:6] > 0)
        assert float(trajectory[:, :, 9].min()) >= 0.0
        assert float(trajectory[:, :, 9].max()) <= 1.0
        assert any(item.primitive == expected_primitive for item in compiled.events)


def test_train_motion_program_smoke(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "motion_program_data"
    model_dir = tmp_path / "motion_program_ckpt"
    data_dir.mkdir()
    _write_motion_program_training_data(data_dir)

    import src.motion_program.train as train_mod

    monkeypatch.setattr(train_mod, "build_text_encoder", lambda *_args, **_kwargs: (object(), object(), 6))

    def fake_encode_prompts(*, prompts, tokenizer, text_encoder, device, max_length=64):  # noqa: ARG001
        batch = len(prompts)
        return {
            "encoder_hidden_states": torch.ones((batch, 4, 6), dtype=torch.float32, device=device),
            "encoder_attention_mask": torch.ones((batch, 4), dtype=torch.bool, device=device),
            "global_hidden_states": torch.ones((batch, 1, 6), dtype=torch.float32, device=device),
        }

    monkeypatch.setattr(train_mod, "encode_prompts", fake_encode_prompts)

    original_predictor = train_mod.MotionProgramPredictor
    monkeypatch.setattr(
        train_mod,
        "MotionProgramPredictor",
        lambda *, text_hidden_size: original_predictor(
            text_hidden_size=text_hidden_size,
            hidden_size=32,
            num_layers=1,
            num_heads=4,
        ),
    )

    result = run_motion_program_training(
        data_dir=str(data_dir),
        model_dir=str(model_dir),
        text_encoder_name_or_path="dummy",
        batch_size=2,
        epochs=1,
        learning_rate=1e-3,
        device="cpu",
    )

    assert Path(result["final_model_dir"], "model.pt").exists()
    training_config = json.loads(Path(model_dir, "training_config.json").read_text(encoding="utf-8"))
    assert training_config["base_state_strategy"] == "program_json_only_defaults_at_inference"


def test_infer_motion_program_smoke(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    output_path = tmp_path / "result.pt"
    image_path = tmp_path / "layer.png"
    image_path.write_bytes(b"not-a-real-image")

    model = MotionProgramPredictor(text_hidden_size=6)
    save_motion_program_checkpoint(
        save_dir=checkpoint_dir,
        model=model,
        text_encoder_name_or_path="dummy",
        training_config={"source": "test"},
    )

    import src.motion_program.infer as infer_mod

    monkeypatch.setattr(infer_mod, "build_text_encoder", lambda *_args, **_kwargs: (object(), object(), 6))

    def fake_encode_prompts(*, prompts, tokenizer, text_encoder, device, max_length=64):  # noqa: ARG001
        batch = len(prompts)
        return {
            "encoder_hidden_states": torch.ones((batch, 4, 6), dtype=torch.float32, device=device),
            "encoder_attention_mask": torch.ones((batch, 4), dtype=torch.bool, device=device),
            "global_hidden_states": torch.ones((batch, 1, 6), dtype=torch.float32, device=device),
        }

    monkeypatch.setattr(infer_mod, "encode_prompts", fake_encode_prompts)
    monkeypatch.setattr(infer_mod, "generate_json_from_keyframe_data_v1", lambda keyframe_json: {"layers": len(keyframe_json["layers"])})

    result = run_motion_program_inference(
        prompt="向右移动",
        output_path=str(output_path),
        checkpoint_dir=str(checkpoint_dir),
        image_path=str(image_path),
        mars_json_converter="direct",
        device="cpu",
    )

    saved = torch.load(output_path, map_location="cpu")
    metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
    assert tuple(saved.shape) == (1, FRAME_COUNT, 10)
    assert Path(result["program_path"]).exists()
    assert Path(result["intermediate_json_path"]).exists()
    assert Path(result["mars_json_path"]).exists()
    assert metadata["base_state_strategy"] == "fixed_defaults_unless_image_path_is_given"
