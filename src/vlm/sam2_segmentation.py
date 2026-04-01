#!/usr/bin/env python3
"""
SAM2 图片分割模块 - Mars 集成版

功能:
  - 单张图片分割
  - 支持三种提示模式: 点提示、框提示、自动分割
  - 输出可视化结果和原始掩码
  - 集成到 Mars 命令行工具中

安装:
  pip install torch torchvision opencv-python numpy pillow tqdm
  pip install git+https://github.com/facebookresearch/sam2.git

用法:
  1) 自动分割 (生成多个掩码):
     python sam2_image_demo.py --input image.png --output result.png
  
  2) 点提示 (支持多个点, pos=前景 neg=背景):
     python sam2_image_demo.py --input image.png --point 320 240 pos --output result.png
     python sam2_image_demo.py --input image.png --point 320 240 pos --point 400 300 neg --output result.png
  
  3) 框提示 (x1 y1 x2 y2):
     python sam2_image_demo.py --input image.png --box 100 100 500 400 --output result.png
  
  4) 保存所有掩码为单独文件:
     python sam2_image_demo.py --input image.png --save-masks masks/ --output result.png
  
  5) 提取掩码区域为独立图片 (透明背景):
     python sam2_image_demo.py --input image.png --extract-objects objects/ --output result.png
  
  6) 提取掩码区域为独立图片 (裁剪边界框):
     python sam2_image_demo.py --input image.png --extract-objects objects/ --crop --output result.png

参数:
  --model-size: 模型大小 tiny/small/base-plus/large (默认 tiny，最快)
  --topk: 自动模式下保留前 K 个最大掩码 (默认 5)
  --device: 运行设备 cuda/cpu (默认自动检测)
  --extract-objects: 提取掩码对应的图片区域并保存
  --crop: 裁剪到最小边界框 (配合 --extract-objects 使用)
"""
import argparse
import os
import math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import List, Tuple, Optional
import torch

try:
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
except ImportError:
    raise SystemExit(
        "SAM2 未安装。请运行:\n"
        "pip install git+https://github.com/facebookresearch/sam2.git"
    )


def load_image(path: str) -> np.ndarray:
    """加载图片为 RGB numpy array"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'图片不存在: {path}')
    img = Image.open(path).convert('RGB')
    return np.array(img)


def parse_points(point_args: Optional[List[str]]) -> List[Tuple[int, int, int]]:
    """解析点提示参数: x y pos|neg"""
    points = []
    if not point_args:
        return points
    if len(point_args) % 3 != 0:
        raise ValueError('--point 参数格式: x y pos|neg (三个一组)')
    for i in range(0, len(point_args), 3):
        x = int(point_args[i])
        y = int(point_args[i + 1])
        label_str = point_args[i + 2].lower()
        label = 1 if label_str == 'pos' else 0
        points.append((x, y, label))
    return points


def build_sam2_predictor(model_size: str, device: str) -> SAM2ImagePredictor:
    """从 HuggingFace 加载 SAM2 模型"""
    model_size = (model_size or "").strip().lower().replace("_", "-")
    if model_size == "base":
        model_size = "base-plus"
    model_map = {
        'tiny': 'facebook/sam2-hiera-tiny',
        'small': 'facebook/sam2-hiera-small',
        'base-plus': 'facebook/sam2-hiera-base-plus',
        'large': 'facebook/sam2-hiera-large',
    }
    if model_size not in model_map:
        raise ValueError(f'不支持的模型大小: {model_size}. 可选: {list(model_map.keys())}')
    
    print(f'[INFO] 加载 SAM2 模型: {model_map[model_size]} 到设备 {device}...')
    predictor = SAM2ImagePredictor.from_pretrained(model_map[model_size], device=device)
    return predictor


def build_sam2_auto_generator(
    model_size: str,
    device: str,
    *,
    min_mask_region_area: int = 64,
    pred_iou_thresh: float = 0.8,
    stability_score_thresh: float = 0.9,
) -> SAM2AutomaticMaskGenerator:
    """构建自动掩码生成器（优先使用本地 checkpoint，找不到时再访问 HuggingFace）。"""

    model_size = (model_size or "").strip().lower().replace("_", "-")
    if model_size == "base":
        model_size = "base-plus"

    model_map = {
        'tiny': 'facebook/sam2-hiera-tiny',
        'small': 'facebook/sam2-hiera-small',
        'base-plus': 'facebook/sam2-hiera-base-plus',
        'large': 'facebook/sam2-hiera-large',
    }
    ckpt_name_map = {
        'tiny': 'sam2_hiera_tiny.pt',
        'small': 'sam2_hiera_small.pt',
        'base-plus': 'sam2_hiera_base_plus.pt',
        'large': 'sam2_hiera_large.pt',
    }
    config_map = {
        'tiny': 'configs/sam2/sam2_hiera_t.yaml',
        'small': 'configs/sam2/sam2_hiera_s.yaml',
        'base-plus': 'configs/sam2/sam2_hiera_b+.yaml',
        'large': 'configs/sam2/sam2_hiera_l.yaml',
    }

    if model_size not in model_map:
        raise ValueError(f'不支持的模型大小: {model_size}. 可选: {list(model_map.keys())}')

    model_id = model_map[model_size]
    print(f'[INFO] 加载 SAM2 自动生成器: {model_id} 到设备 {device}...')

    from sam2.build_sam import build_sam2, build_sam2_hf

    # 1) 优先尝试本地 checkpoint（完全离线）
    ckpt_candidates = []

    # 尺寸特定环境变量，例如: SAM2_CKPT_TINY=/path/to/sam2_hiera_tiny.pt
    env_specific = os.environ.get(f'SAM2_CKPT_{model_size.replace("-", "_").upper()}')
    if env_specific:
        ckpt_candidates.append(env_specific)

    # 通用环境变量: SAM2_CKPT_PATH=/path/to/sam2_hiera_*.pt
    env_generic = os.environ.get('SAM2_CKPT_PATH')
    if env_generic:
        ckpt_candidates.append(env_generic)

    # 项目默认目录: checkpoints/sam2/<ckpt_name>
    ckpt_name = ckpt_name_map[model_size]
    local_default = Path(__file__).resolve().parent.parent / 'checkpoints' / 'sam2' / ckpt_name
    ckpt_candidates.append(str(local_default))

    for ckpt in ckpt_candidates:
        if ckpt and os.path.isfile(ckpt):
            print(f'[INFO] 使用本地 SAM2 checkpoint: {ckpt}')
            sam2_model = build_sam2(
                config_file=config_map[model_size],
                ckpt_path=ckpt,
                device=device,
            )
            return SAM2AutomaticMaskGenerator(
                sam2_model,
                min_mask_region_area=int(min_mask_region_area),
                pred_iou_thresh=float(pred_iou_thresh),
                stability_score_thresh=float(stability_score_thresh),
            )

    # 2) 找不到本地文件时，最后才尝试从 HuggingFace 下载
    print('[INFO] 未找到本地 SAM2 checkpoint，尝试从 HuggingFace 下载（需要外网或镜像）...')
    sam2_model = build_sam2_hf(model_id, device=device)
    return SAM2AutomaticMaskGenerator(
        sam2_model,
        min_mask_region_area=int(min_mask_region_area),
        pred_iou_thresh=float(pred_iou_thresh),
        stability_score_thresh=float(stability_score_thresh),
    )


def segment_with_points(
    predictor: SAM2ImagePredictor,
    image: np.ndarray,
    points: List[Tuple[int, int, int]]
) -> List[np.ndarray]:
    """使用点提示分割"""
    predictor.set_image(image)
    point_coords = np.array([[x, y] for x, y, _ in points])
    point_labels = np.array([label for _, _, label in points])
    
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True
    )
    # 返回所有候选掩码 (通常3个)
    return [masks[i] for i in range(len(masks))]


def segment_with_box(
    predictor: SAM2ImagePredictor,
    image: np.ndarray,
    box: List[int]
) -> List[np.ndarray]:
    """使用框提示分割"""
    predictor.set_image(image)
    box_arr = np.array(box)
    
    masks, scores, _ = predictor.predict(
        box=box_arr,
        multimask_output=True
    )
    return [masks[i] for i in range(len(masks))]


def segment_automatic(
    generator: SAM2AutomaticMaskGenerator,
    image: np.ndarray,
    topk: int
) -> List[np.ndarray]:
    """自动分割，返回前 topk 个最大掩码"""
    print('[INFO] 自动生成掩码中...')
    masks_data = generator.generate(image)
    
    # 按面积排序
    sorted_masks = sorted(masks_data, key=lambda m: m['area'], reverse=True)
    
    # 取前 topk
    top_masks = sorted_masks[:topk]
    return [m['segmentation'] for m in top_masks]


def visualize_masks(image: np.ndarray, masks: List[np.ndarray], alpha: float = 0.5) -> np.ndarray:
    """在图片上叠加掩码可视化"""
    output = image.copy()
    palette = [
        (0, 255, 0),    # 绿
        (255, 0, 0),    # 红
        (0, 0, 255),    # 蓝
        (255, 255, 0),  # 黄
        (255, 0, 255),  # 品红
        (0, 255, 255),  # 青
        (255, 128, 0),  # 橙
        (128, 0, 255),  # 紫
        (0, 128, 255),  # 天蓝
        (128, 255, 0),  # 黄绿
    ]
    
    for idx, mask in enumerate(masks):
        if mask.ndim > 2:
            mask = np.squeeze(mask)
        mask_bool = mask.astype(bool)
        color = np.array(palette[idx % len(palette)], dtype=np.uint8)
        output[mask_bool] = (alpha * color + (1 - alpha) * output[mask_bool]).astype(np.uint8)
    
    return output


def save_masks(masks: List[np.ndarray], save_dir: str):
    """保存每个掩码为单独的 PNG 文件"""
    os.makedirs(save_dir, exist_ok=True)
    for idx, mask in enumerate(masks):
        if mask.ndim > 2:
            mask = np.squeeze(mask)
        mask_binary = (mask.astype(np.uint8) * 255)
        mask_path = os.path.join(save_dir, f'mask_{idx:03d}.png')
        Image.fromarray(mask_binary).save(mask_path)
    print(f'[INFO] 已保存 {len(masks)} 个掩码到 {save_dir}')


def extract_objects(image: np.ndarray, masks: List[np.ndarray], save_dir: str, crop: bool = False):
    """提取掩码对应的图片区域并保存为独立图片
    
    Args:
        image: 原始图片 (H, W, 3)
        masks: 掩码列表
        save_dir: 保存目录
        crop: 是否裁剪到最小边界框
    """
    os.makedirs(save_dir, exist_ok=True)
    
    for idx, mask in enumerate(masks):
        if mask.ndim > 2:
            mask = np.squeeze(mask)
        
        # 转为布尔掩码
        mask_bool = mask.astype(bool)
        
        if crop:
            # 裁剪模式: 找到掩码的边界框
            rows = np.any(mask_bool, axis=1)
            cols = np.any(mask_bool, axis=0)
            
            if not np.any(rows) or not np.any(cols):
                print(f'[WARNING] 掩码 {idx} 为空，跳过')
                continue
            
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            
            # 裁剪图片和掩码
            cropped_image = image[y_min:y_max+1, x_min:x_max+1]
            cropped_mask = mask_bool[y_min:y_max+1, x_min:x_max+1]
            
            # 创建 RGBA 图片 (透明背景)
            h, w = cropped_image.shape[:2]
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = cropped_image
            rgba[:, :, 3] = (cropped_mask * 255).astype(np.uint8)
            
            # 保存
            obj_path = os.path.join(save_dir, f'object_{idx:03d}_cropped.png')
            Image.fromarray(rgba, 'RGBA').save(obj_path)
        else:
            # 完整模式: 保持原始图片尺寸，背景透明
            h, w = image.shape[:2]
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = image
            rgba[:, :, 3] = (mask_bool * 255).astype(np.uint8)
            
            # 保存
            obj_path = os.path.join(save_dir, f'object_{idx:03d}.png')
            Image.fromarray(rgba, 'RGBA').save(obj_path)
    
    print(f'[INFO] 已提取 {len(masks)} 个对象图片到 {save_dir} (裁剪模式: {crop})')


def _mask_bbox_and_area(mask_bool: np.ndarray) -> Tuple[Optional[List[int]], int]:
    """Compute bbox [x1,y1,x2,y2] (inclusive) and area (pixel count) for a boolean mask."""
    area = int(mask_bool.sum())
    if area <= 0:
        return None, 0
    rows = np.any(mask_bool, axis=1)
    cols = np.any(mask_bool, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None, 0
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    return [int(x_min), int(y_min), int(x_max), int(y_max)], area


def segment_and_extract_objects(
    *,
    image_path: str,
    output_dir: str,
    model_size: str = "tiny",
    topk: int = 8,
    device: str = "auto",
    crop: bool = True,
    min_area: int = 256,
    amg_min_mask_region_area: int = 64,
    amg_pred_iou_thresh: float = 0.8,
    amg_stability_score_thresh: float = 0.9,
) -> dict:
    """Programmatic helper: SAM2 automatic segmentation -> save masks/crops -> return metadata.

    This is intended for pipeline integration (SAM2 -> VLM -> Mars).

    Returns:
      {
        "image": image_path,
        "image_size": {"w": W, "h": H},
        "objects": [
          {
            "obj_id": 0,
            "mask_path": ".../mask_000.png",
            "crop_path": ".../object_000_cropped.png",
            "bbox_xyxy": [x1,y1,x2,y2],
            "area": 1234
          },
          ...
        ]
      }
    """

    os.makedirs(output_dir, exist_ok=True)
    masks_dir = os.path.join(output_dir, "masks")
    objects_dir = os.path.join(output_dir, "objects")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(objects_dir, exist_ok=True)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    image = load_image(image_path)
    h, w = image.shape[:2]

    with torch.inference_mode():
        generator = build_sam2_auto_generator(
            model_size,
            device,
            min_mask_region_area=int(amg_min_mask_region_area),
            pred_iou_thresh=float(amg_pred_iou_thresh),
            stability_score_thresh=float(amg_stability_score_thresh),
        )
        masks = segment_automatic(generator, image, topk)

    objects = []
    for idx, mask in enumerate(masks):
        if mask.ndim > 2:
            mask = np.squeeze(mask)
        mask_bool = mask.astype(bool)

        bbox, area = _mask_bbox_and_area(mask_bool)
        if bbox is None or area < int(min_area):
            continue

        # Save mask
        mask_binary = (mask_bool.astype(np.uint8) * 255)
        mask_path = os.path.join(masks_dir, f"mask_{idx:03d}.png")
        Image.fromarray(mask_binary).save(mask_path)

        # Save RGBA crop (transparent background)
        x1, y1, x2, y2 = bbox
        if crop:
            cropped_image = image[y1 : y2 + 1, x1 : x2 + 1]
            cropped_mask = mask_bool[y1 : y2 + 1, x1 : x2 + 1]
            hh, ww = cropped_image.shape[:2]
            rgba = np.zeros((hh, ww, 4), dtype=np.uint8)
            rgba[:, :, :3] = cropped_image
            rgba[:, :, 3] = (cropped_mask * 255).astype(np.uint8)
            crop_path = os.path.join(objects_dir, f"object_{idx:03d}_cropped.png")
            Image.fromarray(rgba, "RGBA").save(crop_path)
        else:
            hh, ww = image.shape[:2]
            rgba = np.zeros((hh, ww, 4), dtype=np.uint8)
            rgba[:, :, :3] = image
            rgba[:, :, 3] = (mask_bool * 255).astype(np.uint8)
            crop_path = os.path.join(objects_dir, f"object_{idx:03d}.png")
            Image.fromarray(rgba, "RGBA").save(crop_path)

        objects.append(
            {
                "obj_id": len(objects),
                "mask_path": mask_path,
                "crop_path": crop_path,
                "bbox_xyxy": bbox,
                "area": area,
            }
        )

    return {
        "image": image_path,
        "image_size": {"w": int(w), "h": int(h)},
        "model_size": model_size,
        "device": device,
        "topk": int(topk),
        "crop": bool(crop),
        "min_area": int(min_area),
        "objects": objects,
    }


def main():
    parser = argparse.ArgumentParser(
        description='SAM2 图片分割 Demo',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 自动分割
  python sam2_image_demo.py --input photo.jpg --output result.png

  # 点提示
  python sam2_image_demo.py --input photo.jpg --point 300 200 pos --output result.png

  # 框提示
  python sam2_image_demo.py --input photo.jpg --box 100 100 400 300 --output result.png

  # 保存掩码
  python sam2_image_demo.py --input photo.jpg --save-masks masks/ --output result.png
        """
    )
    
    # 必需参数
    parser.add_argument('--input', required=True, help='输入图片路径')
    parser.add_argument('--output', required=True, help='输出可视化结果路径 (PNG/JPG)')
    
    # 提示模式
    parser.add_argument('--point', nargs='*', action='append',
                        help='点提示: x y pos|neg (可重复多次)')
    parser.add_argument('--box', nargs=4, type=int,
                        help='框提示: x1 y1 x2 y2')
    
    # 自动模式参数
    parser.add_argument('--topk', type=int, default=5,
                        help='自动模式保留前 K 个最大掩码 (默认 5)')
    
    # 模型参数
    parser.add_argument('--model-size', choices=['tiny', 'small', 'base-plus', 'large'],
                        default='tiny', help='模型大小 (默认 tiny)')
    parser.add_argument('--device', default='auto',
                        help='运行设备 cuda/cpu/auto (默认 auto)')
    
    # 输出选项
    parser.add_argument('--save-masks', metavar='DIR',
                        help='保存原始掩码到指定目录')
    parser.add_argument('--extract-objects', metavar='DIR',
                        help='提取对象区域保存目录 (保存透明背景PNG)')
    parser.add_argument('--crop', action='store_true',
                        help='裁剪对象到最小边界框 (配合 --extract-objects 使用)')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='掩码叠加透明度 (默认 0.5)')
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f'[INFO] 使用设备: {device}')
    
    # 加载图片
    print(f'[INFO] 加载图片: {args.input}')
    image = load_image(args.input)
    print(f'[INFO] 图片大小: {image.shape[1]}x{image.shape[0]}')
    
    # 解析点提示
    points = []
    if args.point:
        # flatten nested list
        flat_points = [item for sublist in args.point for item in sublist]
        points = parse_points(flat_points)
        print(f'[INFO] 点提示: {len(points)} 个点')
    
    # 判断模式
    masks = []
    
    with torch.inference_mode():
        if points:
            # 点提示模式
            predictor = build_sam2_predictor(args.model_size, device)
            masks = segment_with_points(predictor, image, points)
            print(f'[INFO] 点提示生成 {len(masks)} 个掩码')
            
        elif args.box:
            # 框提示模式
            predictor = build_sam2_predictor(args.model_size, device)
            masks = segment_with_box(predictor, image, args.box)
            print(f'[INFO] 框提示生成 {len(masks)} 个掩码')
            
        else:
            # 自动模式
            generator = build_sam2_auto_generator(args.model_size, device)
            masks = segment_automatic(generator, image, args.topk)
            print(f'[INFO] 自动生成 {len(masks)} 个掩码')
    
    if len(masks) == 0:
        print('[WARNING] 未生成任何掩码')
        return
    
    # 可视化
    print('[INFO] 生成可视化结果...')
    result = visualize_masks(image, masks, alpha=args.alpha)
    Image.fromarray(result).save(args.output)
    print(f'[INFO] 结果已保存到: {args.output}')
    
    # 保存原始掩码
    if args.save_masks:
        save_masks(masks, args.save_masks)
    
    # 提取对象区域
    if args.extract_objects:
        extract_objects(image, masks, args.extract_objects, crop=args.crop)


if __name__ == '__main__':
    main()
