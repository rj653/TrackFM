"""Convert a Lottie JSON animation into this project's keyframes format.

The output schema matches files under ``data/prepared/keyframes``:

{
  "width": 400,
  "height": 400,
  "time": 2.0,
  "name": "demo",
  "layers": [
    {
      "type": "sprite",
      "name": "Layer 1",
      "id": "1",
      "anchor": [0.5, 0.5],
      "img": "assets/foo.png",
      "data": {
        "position": [[x, y, z], ...],
        "opacity": [1.0, ...],
        "size": [[sx, sy, sz], ...],
        "rotation": [[rx, ry, rz], ...],
        "visible": [1, ...]
      }
    }
  ]
}

The converter intentionally stays dependency-free and supports the most
common Lottie transform fields:
- position ``ks.p`` and split dimensions ``ks.p.s == 1`` with ``x/y/z``
- scale ``ks.s`` (percentage -> ratio)
- rotation ``ks.r`` / ``ks.rz`` (degrees -> radians)
- opacity ``ks.o`` (0-100 -> 0-1)
- anchor ``ks.a`` (normalized to [0, 1] by asset size)

Current assumptions:
- Lottie position and asset size are scaled by ``coord_scale`` (default 100)
  so that the numeric range resembles the existing dataset.
- Only image layers (``ty == 2``) are exported by default.
- In/out points are converted to a binary ``visible`` track.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


PRECOMP_LAYER_TYPE = 0
IMAGE_LAYER_TYPE = 2
SHAPE_LAYER_TYPE = 4


def _clamp_index(value: int, size: int) -> int:
    return max(0, min(size - 1, value))


def _lerp(start: float, end: float, alpha: float) -> float:
    return start + (end - start) * alpha


def _get_value_payload(item: dict[str, Any]) -> Any:
    if "s" in item:
        return item["s"]
    return item.get("e", item)


def _extract_static_value(prop: Any, default: Any) -> Any:
    if prop is None:
        return default
    if isinstance(prop, dict):
        if "k" not in prop:
            return default
        key = prop["k"]
        if isinstance(key, list) and key and isinstance(key[0], dict):
            return _get_value_payload(key[0])
        return key
    return prop


def _interpolate_between(prev_item: dict[str, Any], next_item: dict[str, Any], frame: float) -> Any:
    prev_val = _get_value_payload(prev_item)
    next_val = next_item.get("s", prev_item.get("e", prev_val))
    prev_t = float(prev_item.get("t", 0.0))
    next_t = float(next_item.get("t", prev_t))
    if next_t <= prev_t:
        return prev_val

    hold = int(prev_item.get("h", 0)) == 1
    if hold:
        return prev_val

    alpha = (frame - prev_t) / (next_t - prev_t)
    alpha = max(0.0, min(1.0, alpha))

    if isinstance(prev_val, list) and isinstance(next_val, list):
        return [_lerp(float(a), float(b), alpha) for a, b in zip(prev_val, next_val)]
    return _lerp(float(prev_val), float(next_val), alpha)


def _sample_property(prop: Any, frame: float, default: Any) -> Any:
    if prop is None:
        return default
    if not isinstance(prop, dict):
        return prop

    key = prop.get("k")
    if key is None:
        return default
    if not isinstance(key, list):
        return key
    if not key:
        return default
    if not isinstance(key[0], dict):
        return key

    if frame <= float(key[0].get("t", 0.0)):
        return _get_value_payload(key[0])

    for idx in range(len(key) - 1):
        current = key[idx]
        nxt = key[idx + 1]
        if float(current.get("t", 0.0)) <= frame < float(nxt.get("t", 0.0)):
            return _interpolate_between(current, nxt, frame)

    return _get_value_payload(key[-1])


def _sample_position(position_prop: Any, frame: float) -> list[float]:
    if isinstance(position_prop, dict) and int(position_prop.get("s", 0)) == 1:
        x_prop = position_prop.get("x")
        y_prop = position_prop.get("y")
        z_prop = position_prop.get("z")
        x = _sample_property(x_prop, frame, 0.0)
        y = _sample_property(y_prop, frame, 0.0)
        z = _sample_property(z_prop, frame, 0.0) if z_prop is not None else 0.0
        return [float(x), float(y), float(z)]

    sampled = _sample_property(position_prop, frame, [0.0, 0.0, 0.0])
    if not isinstance(sampled, list):
        return [float(sampled), 0.0, 0.0]
    if len(sampled) == 2:
        return [float(sampled[0]), float(sampled[1]), 0.0]
    return [float(sampled[0]), float(sampled[1]), float(sampled[2])]


def _as_vec3(value: Any, default: list[float]) -> list[float]:
    if isinstance(value, list):
        if len(value) >= 3:
            return [float(value[0]), float(value[1]), float(value[2])]
        if len(value) == 2:
            return [float(value[0]), float(value[1]), default[2]]
        if len(value) == 1:
            return [float(value[0]), default[1], default[2]]
    if value is None:
        return default
    return [float(value), default[1], default[2]]


def _resolve_asset_map(lottie: dict[str, Any]) -> dict[str, dict[str, Any]]:
    assets = lottie.get("assets", [])
    result: dict[str, dict[str, Any]] = {}
    for asset in assets:
        asset_id = asset.get("id")
        if asset_id:
            result[str(asset_id)] = asset
    return result


def _resolve_image_path(asset: dict[str, Any] | None) -> str | None:
    if not asset:
        return None
    filename = asset.get("p")
    folder = asset.get("u", "")
    if not filename:
        return None
    if folder:
        return str(Path(folder) / filename)
    return str(filename)


def _resolve_asset_size(asset: dict[str, Any] | None) -> tuple[float, float]:
    if not asset:
        return 100.0, 100.0
    width = float(asset.get("w", 100.0) or 100.0)
    height = float(asset.get("h", 100.0) or 100.0)
    return width, height


def _flatten_points(points: list[Any]) -> list[list[float]]:
    result: list[list[float]] = []
    for point in points:
        if isinstance(point, list) and len(point) >= 2:
            result.append([float(point[0]), float(point[1])])
    return result


def _extract_shape_size_from_items(items: list[dict[str, Any]]) -> tuple[float, float] | None:
    min_x: float | None = None
    max_x: float | None = None
    min_y: float | None = None
    max_y: float | None = None

    def update_bounds(points: list[list[float]]) -> None:
        nonlocal min_x, max_x, min_y, max_y
        for x, y in points:
            min_x = x if min_x is None else min(min_x, x)
            max_x = x if max_x is None else max(max_x, x)
            min_y = y if min_y is None else min(min_y, y)
            max_y = y if max_y is None else max(max_y, y)

    for item in items:
        item_type = item.get("ty")
        if item_type == "gr":
            nested = _extract_shape_size_from_items(item.get("it", []))
            if nested is not None:
                w, h = nested
                update_bounds([[0.0, 0.0], [w, h]])
        elif item_type == "rc":
            size = _extract_static_value(item.get("s"), [100.0, 100.0])
            size = _as_vec3(size, [100.0, 100.0, 0.0])
            update_bounds([[-size[0] / 2, -size[1] / 2], [size[0] / 2, size[1] / 2]])
        elif item_type == "el":
            size = _extract_static_value(item.get("s"), [100.0, 100.0])
            size = _as_vec3(size, [100.0, 100.0, 0.0])
            update_bounds([[-size[0] / 2, -size[1] / 2], [size[0] / 2, size[1] / 2]])
        elif item_type == "sh":
            shape_data = _extract_static_value(item.get("ks"), {})
            if isinstance(shape_data, dict):
                verts = _flatten_points(shape_data.get("v", []))
                if verts:
                    update_bounds(verts)

    if min_x is None or max_x is None or min_y is None or max_y is None:
        return None
    return max(1.0, max_x - min_x), max(1.0, max_y - min_y)


def _normalize_anchor(anchor: list[float], asset_width: float, asset_height: float) -> list[float]:
    if asset_width <= 0 or asset_height <= 0:
        return [0.5, 0.5]
    return [
        max(0.0, min(1.0, anchor[0] / asset_width)),
        max(0.0, min(1.0, anchor[1] / asset_height)),
    ]


def _sample_layer(
    layer: dict[str, Any],
    asset_map: dict[str, dict[str, Any]],
    sample_frames: list[float],
    coord_scale: float,
    *,
    base_transform: dict[str, Any] | None = None,
    layer_name_prefix: str = "",
) -> dict[str, Any]:
    transform = layer.get("ks", {})
    asset = asset_map.get(str(layer.get("refId", "")))
    layer_type = int(layer.get("ty", -1))

    asset_width, asset_height = _resolve_asset_size(asset)
    img_path = _resolve_image_path(asset)
    if layer_type == SHAPE_LAYER_TYPE:
        shape_size = _extract_shape_size_from_items(layer.get("shapes", []))
        if shape_size is not None:
            asset_width, asset_height = shape_size
        img_path = f"shape_assets/{layer.get('ind', 'layer')}.png"
    elif layer_type == PRECOMP_LAYER_TYPE:
        asset_width = float(layer.get("w", asset_width) or asset_width)
        asset_height = float(layer.get("h", asset_height) or asset_height)
        img_path = f"precomp_assets/{layer.get('refId', layer.get('ind', 'layer'))}.png"

    anchor_raw = _as_vec3(_extract_static_value(transform.get("a"), [asset_width / 2, asset_height / 2, 0.0]), [asset_width / 2, asset_height / 2, 0.0])
    anchor = _normalize_anchor(anchor_raw, asset_width, asset_height)

    in_frame = int(float(layer.get("ip", sample_frames[0] if sample_frames else 0.0)))
    out_frame = int(float(layer.get("op", sample_frames[-1] + 1 if sample_frames else 1.0)))

    position_track: list[list[float]] = []
    opacity_track: list[float] = []
    size_track: list[list[float]] = []
    rotation_track: list[list[float]] = []
    visible_track: list[int] = []

    for frame in sample_frames:
        position = _sample_position(transform.get("p"), frame)
        scale = _as_vec3(_sample_property(transform.get("s"), frame, [100.0, 100.0, 100.0]), [100.0, 100.0, 100.0])
        opacity = float(_sample_property(transform.get("o"), frame, 100.0))
        rotation_deg = _sample_property(transform.get("r"), frame, None)
        if rotation_deg is None:
            rotation_deg = _sample_property(transform.get("rz"), frame, 0.0)
        rotation_deg = float(rotation_deg)

        if base_transform is not None:
            parent_position = base_transform["position"]
            parent_scale = base_transform["scale"]
            parent_rotation = base_transform["rotation"]
            parent_opacity = base_transform["opacity"]
            parent_visible = base_transform["visible"]

            position = [
                parent_position[0] + position[0] * parent_scale[0] / 100.0,
                parent_position[1] + position[1] * parent_scale[1] / 100.0,
                parent_position[2] + position[2] * parent_scale[2] / 100.0,
            ]
            scale = [
                scale[0] * parent_scale[0] / 100.0,
                scale[1] * parent_scale[1] / 100.0,
                scale[2] * parent_scale[2] / 100.0,
            ]
            rotation_deg += parent_rotation
            opacity = opacity * parent_opacity / 100.0
        else:
            parent_visible = 1

        position_track.append(
            [
                float(position[0]) / coord_scale,
                float(position[1]) / coord_scale,
                float(position[2]) / coord_scale,
            ]
        )
        size_track.append(
            [
                asset_width * float(scale[0]) / 100.0 / coord_scale,
                asset_height * float(scale[1]) / 100.0 / coord_scale,
                max(float(scale[2]) / 100.0, 1.0),
            ]
        )
        rotation_track.append([0.0, 0.0, math.radians(rotation_deg)])
        opacity_track.append(max(0.0, min(1.0, opacity / 100.0)))
        visible_track.append(1 if parent_visible and in_frame <= frame < out_frame else 0)

    layer_name = layer.get("nm") or f"Layer_{layer.get('ind', 0)}"
    if layer_name_prefix:
        layer_name = f"{layer_name_prefix}/{layer_name}"
    return {
        "type": "sprite",
        "name": layer_name,
        "id": str(layer.get("ind", layer_name)),
        "anchor": anchor,
        "img": img_path or f"{layer_name}.png",
        "data": {
            "position": position_track,
            "opacity": opacity_track,
            "size": size_track,
            "rotation": rotation_track,
            "visible": visible_track,
        },
    }


def _sample_transform_state(layer: dict[str, Any], frame: float) -> dict[str, Any]:
    transform = layer.get("ks", {})
    in_frame = int(float(layer.get("ip", frame)))
    out_frame = int(float(layer.get("op", frame + 1)))
    position = _sample_position(transform.get("p"), frame)
    scale = _as_vec3(_sample_property(transform.get("s"), frame, [100.0, 100.0, 100.0]), [100.0, 100.0, 100.0])
    opacity = float(_sample_property(transform.get("o"), frame, 100.0))
    rotation = _sample_property(transform.get("r"), frame, None)
    if rotation is None:
        rotation = _sample_property(transform.get("rz"), frame, 0.0)
    visible = 1 if in_frame <= frame < out_frame else 0
    return {
        "position": position,
        "scale": scale,
        "rotation": float(rotation),
        "opacity": opacity,
        "visible": visible,
    }


def _convert_layer_tree(
    layer: dict[str, Any],
    lottie: dict[str, Any],
    asset_map: dict[str, dict[str, Any]],
    sample_frames: list[float],
    coord_scale: float,
    *,
    base_transform: dict[str, Any] | None = None,
    layer_name_prefix: str = "",
) -> list[dict[str, Any]]:
    layer_type = int(layer.get("ty", -1))
    if layer_type in {IMAGE_LAYER_TYPE, SHAPE_LAYER_TYPE}:
        return [
            _sample_layer(
                layer,
                asset_map,
                sample_frames,
                coord_scale,
                base_transform=base_transform,
                layer_name_prefix=layer_name_prefix,
            )
        ]

    if layer_type != PRECOMP_LAYER_TYPE:
        return []

    ref_id = str(layer.get("refId", ""))
    asset = asset_map.get(ref_id, {})
    child_layers = asset.get("layers", [])
    converted: list[dict[str, Any]] = []
    precomp_prefix = layer.get("nm") or ref_id or "precomp"

    for child in child_layers:
        if base_transform is None:
            child_base = None
        else:
            # If a precomp is nested, use the parent's first sampled transform
            child_base = base_transform

        # Precomp's own transform is applied to all children. We approximate
        # this by sampling its transform at the first frame of the output.
        precomp_transform = _sample_transform_state(layer, sample_frames[0] if sample_frames else 0.0)
        if child_base is not None:
            precomp_transform = {
                "position": [
                    child_base["position"][0] + precomp_transform["position"][0] * child_base["scale"][0] / 100.0,
                    child_base["position"][1] + precomp_transform["position"][1] * child_base["scale"][1] / 100.0,
                    child_base["position"][2] + precomp_transform["position"][2] * child_base["scale"][2] / 100.0,
                ],
                "scale": [
                    precomp_transform["scale"][0] * child_base["scale"][0] / 100.0,
                    precomp_transform["scale"][1] * child_base["scale"][1] / 100.0,
                    precomp_transform["scale"][2] * child_base["scale"][2] / 100.0,
                ],
                "rotation": precomp_transform["rotation"] + child_base["rotation"],
                "opacity": precomp_transform["opacity"] * child_base["opacity"] / 100.0,
                "visible": 1 if precomp_transform["visible"] and child_base["visible"] else 0,
            }
        converted.extend(
            _convert_layer_tree(
                child,
                lottie,
                asset_map,
                sample_frames,
                coord_scale,
                base_transform=precomp_transform,
                layer_name_prefix=f"{layer_name_prefix}/{precomp_prefix}" if layer_name_prefix else precomp_prefix,
            )
        )
    return converted


def convert_lottie_to_keyframes(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    frames: int = 60,
    coord_scale: float = 100.0,
    include_hidden: bool = False,
) -> dict[str, Any]:
    input_path = Path(input_path)
    lottie = json.loads(input_path.read_text(encoding="utf-8"))

    width = int(lottie.get("w", 400))
    height = int(lottie.get("h", 400))
    frame_rate = float(lottie.get("fr", 30.0) or 30.0)
    in_point = float(lottie.get("ip", 0.0) or 0.0)
    out_point = float(lottie.get("op", frames) or frames)
    duration = max(0.0, (out_point - in_point) / frame_rate)
    name = str(lottie.get("nm") or input_path.stem)

    if frames <= 0:
        raise ValueError("frames must be > 0")

    if out_point <= in_point:
        out_point = in_point + frames

    if frames == 1:
        sample_frames = [in_point]
    else:
        step = (out_point - in_point) / (frames - 1)
        sample_frames = [in_point + idx * step for idx in range(frames)]

    asset_map = _resolve_asset_map(lottie)
    layers = []
    for layer in lottie.get("layers", []):
        converted_group = _convert_layer_tree(
            layer,
            lottie,
            asset_map,
            sample_frames,
            coord_scale,
        )
        for converted in converted_group:
            if not include_hidden and sum(converted["data"]["visible"]) == 0:
                continue
            layers.append(converted)

    result = {
        "width": width,
        "height": height,
        "time": duration,
        "name": name,
        "layers": layers,
    }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Lottie JSON to project keyframes JSON.")
    parser.add_argument("input", help="Path to Lottie JSON")
    parser.add_argument(
        "--output",
        "-o",
        help="Output keyframes JSON path. Defaults to <input>.keyframes.json",
    )
    parser.add_argument(
        "--frames",
        "-f",
        type=int,
        default=60,
        help="Number of frames to sample into the output track",
    )
    parser.add_argument(
        "--coord-scale",
        type=float,
        default=100.0,
        help="Divide Lottie pixel coordinates/sizes by this value",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Keep layers that are invisible for all sampled frames",
    )
    args = parser.parse_args()

    output = args.output
    if output is None:
        output = str(Path(args.input).with_suffix(".keyframes.json"))

    convert_lottie_to_keyframes(
        args.input,
        output,
        frames=args.frames,
        coord_scale=args.coord_scale,
        include_hidden=args.include_hidden,
    )
    print(f"Saved keyframes JSON to: {output}")


if __name__ == "__main__":
    main()
