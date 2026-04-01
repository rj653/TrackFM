from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from src.sam2_segmentation import segment_and_extract_objects
from src.vlm.qwen_vl_objects import QwenVLError, describe_crop_with_qwen_vl


@dataclass
class Sam2VlmObjectResult:
    obj_id: int
    bbox_xyxy: List[int]
    area: int
    crop_path: str
    mask_path: str
    meaningful: bool
    label: Optional[str] = None
    description: Optional[str] = None
    motion_prompts: Optional[List[str]] = None
    reason: Optional[str] = None


def _transparent_fraction_rgba(image_path: str | Path) -> float:
    img = Image.open(image_path).convert("RGBA")
    alpha = img.getchannel("A")
    data = alpha.getdata()
    total = len(data)
    if total == 0:
        return 1.0
    transparent = sum(1 for a in data if a == 0)
    return transparent / total


def run_sam2_vlm_pipeline(
    image_path: str | Path,
    *,
    output_dir: str | Path,
    sam2_model_size: str = "tiny",
    sam2_topk: int = 15,
    sam2_device: Optional[str] = None,
    min_area: int = 800,
    max_transparent_fraction: float = 0.98,
    qwen_api_key: Optional[str] = None,
    vlm_model: str = "qwen-vl-plus",
    motion_model: str = "qwen-turbo",
    num_motion_prompts: int = 3,
    language: str = "zh",
    timeout_s: float = 60.0,
    keep_meaningless: bool = False,
) -> Dict[str, Any]:
    """SAM2 segment -> per-object VLM label/desc + constrained motion prompts.

    If an object crop is likely meaningless, it is either skipped (default) or
    included with meaningful=false when keep_meaningless=True.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sam2_out = segment_and_extract_objects(
        image_path=image_path,
        output_dir=output_dir,
        model_size=sam2_model_size,
        topk=sam2_topk,
        device=sam2_device,
        crop=True,
        min_area=min_area,
    )

    results: List[Sam2VlmObjectResult] = []

    for obj in sam2_out.get("objects", []):
        crop_path = obj.get("crop_path")
        if not crop_path:
            continue

        obj_id = int(obj.get("obj_id", -1))
        bbox_xyxy = list(obj.get("bbox_xyxy", []))
        area = int(obj.get("area", 0))
        mask_path = str(obj.get("mask_path", ""))

        # Cheap pre-filter: mostly-transparent crop usually means tiny fragment.
        try:
            tfrac = _transparent_fraction_rgba(crop_path)
        except Exception:
            tfrac = 0.0

        if tfrac >= max_transparent_fraction:
            if keep_meaningless:
                results.append(
                    Sam2VlmObjectResult(
                        obj_id=obj_id,
                        bbox_xyxy=bbox_xyxy,
                        area=area,
                        crop_path=str(crop_path),
                        mask_path=mask_path,
                        meaningful=False,
                        label=None,
                        description=None,
                        motion_prompts=[],
                        reason=f"transparent_fraction={tfrac:.3f}",
                    )
                )
            continue

        try:
            desc = describe_crop_with_qwen_vl(
                crop_path=crop_path,
                qwen_api_key=qwen_api_key,
                vlm_model=vlm_model,
                motion_model=motion_model,
                num_motion_prompts=num_motion_prompts,
                language=language,
                timeout_s=timeout_s,
            )
        except QwenVLError as e:
            if keep_meaningless:
                results.append(
                    Sam2VlmObjectResult(
                        obj_id=obj_id,
                        bbox_xyxy=bbox_xyxy,
                        area=area,
                        crop_path=str(crop_path),
                        mask_path=mask_path,
                        meaningful=False,
                        label=None,
                        description=None,
                        motion_prompts=[],
                        reason=f"vlm_error: {e}",
                    )
                )
            continue

        meaningful = bool(desc.get("meaningful", False))
        if not meaningful and not keep_meaningless:
            continue

        results.append(
            Sam2VlmObjectResult(
                obj_id=obj_id,
                bbox_xyxy=bbox_xyxy,
                area=area,
                crop_path=str(crop_path),
                mask_path=mask_path,
                meaningful=meaningful,
                label=desc.get("label"),
                description=desc.get("description"),
                motion_prompts=list(desc.get("motion_prompts", []) or []),
                reason=None,
            )
        )

    payload = {
        "image": str(image_path),
        "sam2": {
            "model_size": sam2_model_size,
            "topk": sam2_topk,
            "min_area": min_area,
        },
        "vlm": {
            "vlm_model": vlm_model,
            "motion_model": motion_model,
            "num_motion_prompts": num_motion_prompts,
            "language": language,
        },
        "objects": [asdict(r) for r in results],
    }

    out_path = output_dir / f"{Path(image_path).stem}_sam2_vlm.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_json": str(out_path),
        **payload,
    }
