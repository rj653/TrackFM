"""Qwen-VL object recognition via DashScope (OpenAI-compatible) API.

This module provides a small, robust wrapper that:
- Loads a local image file
- Sends it to Qwen-VL as a multimodal chat message
- Parses a STRICT JSON response describing objects in the image

It intentionally focuses only on: "recognize objects -> output structured JSON".
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.paths import get_config_value

_DASHSCOPE_BASE_URL = str(
    os.environ.get(
        "QWEN_BASE_URL",
        get_config_value("qwen_base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
)
_DEFAULT_MODEL = os.environ.get(
    "QWEN_VL_MODEL",
    str(get_config_value("qwen_vl_model", "qwen-vl-plus")),
)
_DEFAULT_MOTION_MODEL = os.environ.get(
    "QWEN_MOTION_MODEL",
    str(get_config_value("qwen_motion_model", "qwen-turbo")),
)


def _get_image_size(image_path: str | Path) -> tuple[int, int]:
    """Return (width, height) of the image using best-effort backends."""
    path = Path(image_path)
    # Pillow first
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        pass

    # OpenCV fallback
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(path))
        if img is None:
            raise ValueError("cv2.imread returned None")
        h, w = img.shape[:2]
        return int(w), int(h)
    except Exception:
        # Unknown size; caller may skip normalization.
        return 0, 0


def _normalize_bbox(
    bbox: List[float] | None,
    width: int,
    height: int,
) -> List[float] | None:
    """Normalize bbox to [x1,y1,x2,y2] in 0..1.

    The VLM may return pixel coords or mixed values; this function normalizes
    each coordinate when it looks like pixels.
    """
    if not bbox or len(bbox) != 4:
        return None
    if width <= 0 or height <= 0:
        return bbox

    x1, y1, x2, y2 = [float(v) for v in bbox]

    def nx(x: float) -> float:
        return x / float(width) if x > 1.5 else x

    def ny(y: float) -> float:
        return y / float(height) if y > 1.5 else y

    x1n, x2n = nx(x1), nx(x2)
    y1n, y2n = ny(y1), ny(y2)

    # Ensure ordering
    if x1n > x2n:
        x1n, x2n = x2n, x1n
    if y1n > y2n:
        y1n, y2n = y2n, y1n

    # Clamp
    x1n = min(max(x1n, 0.0), 1.0)
    x2n = min(max(x2n, 0.0), 1.0)
    y1n = min(max(y1n, 0.0), 1.0)
    y2n = min(max(y2n, 0.0), 1.0)

    # Drop degenerate boxes
    if (x2n - x1n) < 1e-6 or (y2n - y1n) < 1e-6:
        return None
    return [x1n, y1n, x2n, y2n]


class QwenVLError(RuntimeError):
    pass


@dataclass(frozen=True)
class RecognizedObject:
    """A lightweight object description.

    Notes:
      - `bbox` is optional; many VLM outputs are descriptive without coordinates.
      - `confidence` is optional; VLM confidence is often heuristic.
    """

    id: int
    label: str
    description: str
    bbox: Optional[List[float]] = None  # [x1,y1,x2,y2] normalized 0..1
    confidence: Optional[float] = None
    motion_prompts: Optional[List[str]] = None


def _image_to_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        # Fallback; Qwen-VL generally supports png/jpg/webp
        mime = "image/png"

    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_json(text: str) -> Dict[str, Any]:
    """Extract JSON object from model text.

    The model is instructed to return strict JSON, but we keep a fallback parser.
    """

    text = (text or "").strip()
    if not text:
        raise QwenVLError("Empty response from VLM")

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: grab the first {...} block
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise QwenVLError(f"VLM output is not JSON: {text[:400]}")

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise QwenVLError(f"Failed to parse JSON from VLM output: {e}\nRaw: {text[:400]}")


def _coerce_objects(payload: Dict[str, Any]) -> List[RecognizedObject]:
    objs = payload.get("objects")
    if not isinstance(objs, list):
        raise QwenVLError("JSON must contain an 'objects' array")

    out: List[RecognizedObject] = []
    for idx, item in enumerate(objs):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip() or "unknown"
        description = str(item.get("description", "")).strip() or label

        bbox = item.get("bbox")
        if bbox is not None:
            if (
                isinstance(bbox, list)
                and len(bbox) == 4
                and all(isinstance(v, (int, float)) for v in bbox)
            ):
                bbox = [float(v) for v in bbox]
            else:
                bbox = None

        conf = item.get("confidence")
        if conf is not None and isinstance(conf, (int, float)):
            conf = float(conf)
            # keep it in a sensible range
            if conf < 0:
                conf = 0.0
            if conf > 1:
                conf = 1.0
        else:
            conf = None

        out.append(
            RecognizedObject(
                id=int(item.get("id", idx)),
                label=label,
                description=description,
                bbox=bbox,
                confidence=conf,
            )
        )

    return out


def _generic_fallback_motion_prompts(label: str, num_motions: int) -> List[str]:
    """Generic, always-supported whole-object transforms.

    This is used only if the LLM outputs invalid/unusable prompts.
    We intentionally avoid object-specific heuristics.
    """
    candidates = [
        f"{label}轻微抖动",
        f"{label}轻微旋转",
        f"{label}轻微放大",
        f"{label}淡入",
        f"{label}淡出",
        f"{label}闪烁",
    ]
    out: List[str] = []
    for c in candidates:
        if c not in out:
            out.append(c)
        if len(out) >= num_motions:
            break
    return out


def _filter_motion_prompts(label: str, description: str, prompts: List[str], num_motions: int) -> List[str]:
    # Disallow internal-structure motions (model can only do whole-object transforms).
    internal_keywords = [
        "手",
        "脚",
        "头",
        "眼",
        "嘴",
        "头发",
        "发丝",
        "翅",
        "尾巴",
        "树枝",
        "树叶",
        "枝",
        "叶",
        "局部",
        "内部",
    ]

    # Allowed motion categories (global transforms only).
    move_dirs = ["向上", "向下", "向左", "向右", "左上", "右上", "左下", "右下"]
    move_verbs = ["移动", "平移", "滑动", "飘动"]
    size_keywords = ["变大", "变小", "放大", "缩小"]
    opacity_keywords = ["出现", "消失", "淡入", "淡出", "闪烁", "变淡", "透明"]
    rotate_keywords = ["旋转", "顺时针", "逆时针"]
    shake_keywords = ["晃", "抖", "摇摆", "晃动", "抖动"]

    def is_allowed(p: str) -> bool:
        if any(k in p for k in internal_keywords):
            return False
        has_move = any(d in p for d in move_dirs) and any(v in p for v in move_verbs)
        has_size = any(k in p for k in size_keywords)
        has_opacity = any(k in p for k in opacity_keywords)
        has_rotate = any(k in p for k in rotate_keywords)
        has_shake = any(k in p for k in shake_keywords)
        return has_move or has_size or has_opacity or has_rotate or has_shake

    cleaned: List[str] = []
    for p in prompts:
        p = (p or "").strip()
        if not p:
            continue

        # Must be within supported global-transform categories.
        if not is_allowed(p):
            continue

        # Guard against internal motions even if they slipped through.
        if any(k in p for k in internal_keywords):
            continue

        if p not in cleaned:
            cleaned.append(p)
        if len(cleaned) >= num_motions:
            break

    # Fill with sensible defaults if LLM gave poor prompts.
    if len(cleaned) < num_motions:
        for fp in _generic_fallback_motion_prompts(label, num_motions):
            if fp not in cleaned:
                cleaned.append(fp)
            if len(cleaned) >= num_motions:
                break

    return cleaned[:num_motions]


def _generate_motion_prompts_for_objects(
    *,
    client: Any,
    objects: List[RecognizedObject],
    language: str,
    num_motions: int,
    model: str,
    timeout_s: float,
) -> Dict[int, List[str]]:
    """Call a text LLM to propose motion prompts per object.

    Returns:
        { object_id: [prompt1, prompt2, ...] }
    """

    if not objects:
        return {}

    language = (language or "zh").lower()
    num_motions = max(1, min(int(num_motions), 6))

    objs_payload = [
        {"id": o.id, "label": o.label, "description": o.description}
        for o in objects
    ]

    if language.startswith("zh"):
        sys_prompt = (
            "你是一个动效prompt生成助手。"
            "给定图片中的对象列表(包含label与description)，为每个对象生成若干条最可能的动效描述。"
            "动效描述应可直接用作动效生成模型的输入，尽量短、明确、可执行。"
            "【硬约束】你的动效模型只能对对象整体做简单变换，不支持对象内部结构/部件运动。"
            "禁止输出任何内部部件动作/局部变形（例如：手在动/眨眼/头发飘/树枝摆动/翅膀扇动等）。"
            "【允许的动效类别】最好只能从下列全局变换中选择："
            "\n1) 平面8方位移动：向上/向下/向左/向右/向左上/向右上/向左下/向右下 + 移动/平移/滑动/飘动"
            "\n2) 大小改变：变大/变小/放大/缩小（可加‘逐渐/轻微’）"
            "\n3) 透明度：出现/消失/淡入/淡出/闪烁/变淡/透明"
            "\n4) 平面旋转与晃动：旋转/顺时针/逆时针/轻微晃动/轻微抖动/轻微摇摆"
            "只输出严格JSON，不要Markdown，不要解释。\n"
            "输出schema:\n"
            "{\n"
            "  \"motions\": [\n"
            "    {\"id\": 0, \"prompts\": [\"...\", \"...\"]}\n"
            "  ]\n"
            "}\n"
            f"要求：每个对象输出 {num_motions} 条；每条必须属于以上允许类别；每条以对象label开头（例如：'云朵...'）。"
        )
        user_text = "对象列表如下，请按schema输出：\n" + json.dumps(
            objs_payload, ensure_ascii=False
        )
    else:
        sys_prompt = (
            "You are a motion-prompt generator. Given a list of objects (label + description), "
            "produce a few likely motion prompts per object. Output STRICT JSON only (no Markdown). "
            "Schema: {\"motions\":[{\"id\":0,\"prompts\":[\"...\"]}]}. "
            f"Return exactly {num_motions} prompts per object; keep prompts short and actionable."
        )
        user_text = "Objects: " + json.dumps(objs_payload)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.4,
            timeout=timeout_s,
        )
    except Exception as e:
        raise QwenVLError(f"Motion prompt request failed: {e}") from e

    content = (resp.choices[0].message.content or "").strip()
    payload = _extract_json(content)

    motions = payload.get("motions")
    if not isinstance(motions, list):
        raise QwenVLError("Motion JSON must contain a 'motions' array")

    out: Dict[int, List[str]] = {}
    for item in motions:
        if not isinstance(item, dict):
            continue
        obj_id = item.get("id")
        prompts = item.get("prompts")
        if not isinstance(obj_id, int):
            # allow numeric strings
            try:
                obj_id = int(obj_id)
            except Exception:
                continue
        if not isinstance(prompts, list):
            continue
        cleaned: List[str] = []
        for p in prompts:
            if not isinstance(p, str):
                continue
            p = p.strip()
            if p:
                cleaned.append(p)
        if cleaned:
            out[int(obj_id)] = cleaned[:num_motions]

    return out


def recognize_objects_with_qwen_vl(
    image_path: str | Path,
    *,
    qwen_api_key: Optional[str] = None,
    model: str = _DEFAULT_MODEL,
    max_objects: int = 8,
    with_motion_prompts: bool = True,
    num_motion_prompts: int = 3,
    motion_model: str = _DEFAULT_MOTION_MODEL,
    language: str = "zh",
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    """Recognize objects in an image using Qwen-VL and return structured JSON.

    Returns:
      {
        "image": "...",
        "objects": [ {"id":0,"label":"云朵",...}, ... ]
      }

    Environment:
      - QWEN_API_KEY: API key if qwen_api_key is not provided
      - QWEN_VL_MODEL: default model name, e.g. qwen-vl-plus / qwen-vl-max
    """

    api_key = qwen_api_key or os.environ.get("QWEN_API_KEY")
    if not api_key:
        raise QwenVLError("Missing QWEN_API_KEY (pass qwen_api_key or set env var)")

    data_url = _image_to_data_url(image_path)
    img_w, img_h = _get_image_size(image_path)

    # Import lazily to avoid hard dependency issues when module isn't used.
    try:
        from openai import OpenAI
    except Exception as e:  # pragma: no cover
        raise QwenVLError(
            "openai package is required. Install with: pip install openai"
        ) from e

    client = OpenAI(api_key=api_key, base_url=_DASHSCOPE_BASE_URL)

    if language.lower().startswith("zh"):
        sys_prompt = (
            "你是一个视觉理解助手。你的任务是识别图片中的主要对象，并输出严格 JSON。"
            "不要输出任何解释、Markdown、代码块。只输出 JSON。"
            "JSON schema:\n"
            "{\n"
            "  \"objects\": [\n"
            "    {\n"
            "      \"id\": 0,\n"
            "      \"label\": \"对象类别名(中文)\",\n"
            "      \"description\": \"一句话描述(中文)\",\n"
            "      \"bbox\": [x1,y1,x2,y2] 或 null,  # 归一化到0..1\n"
            "      \"confidence\": 0.0-1.0 或 null\n"
            "    }\n"
            "  ]\n"
            "}\n"
            f"要求：最多输出 {max_objects} 个对象；尽可能列出图中所有显著且彼此可分的对象（同类多个也要分别列出）；"
            "宁可多报也不要漏报；不确定的对象也可以列出但 confidence 设低或为 null；"
            "按视觉显著性从高到低排序输出；"
            "bbox 必须是归一化坐标(0..1)。如果不确定 bbox/confidence 就填 null。"
        )
        user_text = "请识别图片中的对象并按 schema 输出。"
    else:
        sys_prompt = (
            "You are a vision understanding assistant. Identify the main objects in the image and output STRICT JSON only. "
            "No explanations, no Markdown, no code fences. Output JSON following schema: "
            "{\"objects\":[{\"id\":0,\"label\":\"...\",\"description\":\"...\",\"bbox\":[x1,y1,x2,y2] or null,\"confidence\":0..1 or null}]}. "
            f"At most {max_objects} objects; if unsure about bbox/confidence, use null."
        )
        user_text = "Identify objects in the image and output JSON." 

    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            timeout=timeout_s,
        )
    except Exception as e:
        raise QwenVLError(f"Qwen-VL request failed: {e}") from e

    content = (resp.choices[0].message.content or "").strip()
    payload = _extract_json(content)
    objects = _coerce_objects(payload)

    # Normalize bbox if needed.
    normalized: List[RecognizedObject] = []
    for o in objects:
        nb = _normalize_bbox(o.bbox, img_w, img_h) if o.bbox is not None else None
        normalized.append(
            RecognizedObject(
                id=o.id,
                label=o.label,
                description=o.description,
                bbox=nb,
                confidence=o.confidence,
            )
        )
    objects = normalized

    motion_map: Dict[int, List[str]] = {}
    if with_motion_prompts:
        try:
            motion_map = _generate_motion_prompts_for_objects(
                client=client,
                objects=objects,
                language=language,
                num_motions=num_motion_prompts,
                model=motion_model,
                timeout_s=timeout_s,
            )
        except Exception as e:
            # Keep object recognition usable even if motion generation fails.
            raise QwenVLError(f"Object recognition succeeded but motion prompt generation failed: {e}")

    return {
        "image": str(image_path),
        "model": model,
        "objects": [
            {
                "id": o.id,
                "label": o.label,
                "description": o.description,
                "bbox": o.bbox,
                "confidence": o.confidence,
                "motion_prompts": _filter_motion_prompts(
                    o.label,
                    o.description,
                    motion_map.get(o.id, []),
                    num_motion_prompts,
                )
                if with_motion_prompts
                else [],
            }
            for o in objects
        ],
    }


def describe_crop_with_qwen_vl(
    crop_path: str | Path,
    *,
    qwen_api_key: Optional[str] = None,
    vlm_model: str = _DEFAULT_MODEL,
    motion_model: str = _DEFAULT_MOTION_MODEL,
    num_motion_prompts: int = 3,
    language: str = "zh",
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    """Describe a single segmented object crop.

    This is designed for SAM2->VLM pipelines where some segments may be noise.
    If the crop is not a meaningful standalone object, returns meaningful=false
    and leaves label/description/motion_prompts as null/empty.

    Returns:
      {
        "image": "...",
        "meaningful": true/false,
        "label": str|null,
        "description": str|null,
        "motion_prompts": [str, ...]
      }
    """

    api_key = qwen_api_key or os.environ.get("QWEN_API_KEY")
    if not api_key:
        raise QwenVLError("Missing QWEN_API_KEY (pass qwen_api_key or set env var)")

    data_url = _image_to_data_url(crop_path)

    try:
        from openai import OpenAI
    except Exception as e:  # pragma: no cover
        raise QwenVLError("openai package is required. Install with: pip install openai") from e

    client = OpenAI(api_key=api_key, base_url=_DASHSCOPE_BASE_URL)

    language = (language or "zh").lower()
    if language.startswith("zh"):
        sys_prompt = (
            "你是一个视觉理解助手。输入是一张由分割模型裁剪出的对象图片(透明背景或局部)。"
            "请判断这张图是否包含一个清晰、可命名的对象。"
            "如果只是噪声/碎片/边缘/无法判断的局部，请返回 meaningful=false。"
            "只输出严格JSON，不要Markdown，不要解释。\n"
            "schema:\n"
            "{\n"
            "  \"meaningful\": true/false,\n"
            "  \"label\": \"对象类别名(中文)\" 或 null,\n"
            "  \"description\": \"一句话描述(中文)\" 或 null\n"
            "}\n"
        )
        user_text = "请按schema输出。"
    else:
        sys_prompt = (
            "You are a vision assistant. The input is a segmented object crop. "
            "Decide if it contains a clear, nameable object. If not, set meaningful=false. "
            "Output STRICT JSON only: {\"meaningful\":true/false,\"label\":string|null,\"description\":string|null}."
        )
        user_text = "Return JSON per schema."

    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]

    try:
        resp = client.chat.completions.create(
            model=vlm_model,
            messages=messages,
            temperature=0.2,
            timeout=timeout_s,
        )
    except Exception as e:
        raise QwenVLError(f"Qwen-VL request failed: {e}") from e

    content = (resp.choices[0].message.content or "").strip()
    payload = _extract_json(content)

    meaningful = bool(payload.get("meaningful", False))
    label = payload.get("label")
    description = payload.get("description")
    if not meaningful:
        return {
            "image": str(crop_path),
            "meaningful": False,
            "label": None,
            "description": None,
            "motion_prompts": [],
        }

    if not isinstance(label, str) or not label.strip():
        label = None
    if not isinstance(description, str) or not description.strip():
        description = None

    if not label:
        # treat as not meaningful if model can't name it
        return {
            "image": str(crop_path),
            "meaningful": False,
            "label": None,
            "description": None,
            "motion_prompts": [],
        }

    obj = RecognizedObject(id=0, label=label.strip(), description=(description or label).strip())
    motion_map = _generate_motion_prompts_for_objects(
        client=client,
        objects=[obj],
        language=language,
        num_motions=num_motion_prompts,
        model=motion_model,
        timeout_s=timeout_s,
    )
    prompts = _filter_motion_prompts(obj.label, obj.description, motion_map.get(0, []), num_motion_prompts)

    return {
        "image": str(crop_path),
        "meaningful": True,
        "label": obj.label,
        "description": obj.description,
        "motion_prompts": prompts,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Recognize objects in an image with Qwen-VL")
    parser.add_argument("image", help="Path to local image")
    parser.add_argument("--model", default=_DEFAULT_MODEL, help="Qwen-VL model name")
    parser.add_argument(
        "--no-motions",
        action="store_true",
        help="Disable motion prompt generation (object recognition only)",
    )
    parser.add_argument(
        "--motion-model",
        default=_DEFAULT_MOTION_MODEL,
        help="Text model for motion prompt generation (e.g. qwen-turbo)",
    )
    parser.add_argument(
        "--num-motions",
        type=int,
        default=3,
        help="Number of motion prompts per object",
    )
    parser.add_argument("--max-objects", type=int, default=8)
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--out", default=None, help="Optional output JSON path")

    args = parser.parse_args()
    result = recognize_objects_with_qwen_vl(
        args.image,
        model=args.model,
        max_objects=args.max_objects,
        language=args.lang,
        with_motion_prompts=not args.no_motions,
        num_motion_prompts=args.num_motions,
        motion_model=args.motion_model,
    )

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
