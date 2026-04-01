# OmniLottie V2 Motion Program Plan

## 论文技术路线摘要
- 论文的核心不是直接生成原始动画 JSON，而是先把动画压缩成更有语义的参数化表示，再让模型在这个表示上生成。
- 关键步骤是：数据构建、多模态标注、结构化参数化、序列生成、反解码成可执行动画。
- 这种做法的直接收益是减少格式噪声、提升运动语义密度、降低逐帧抖动。

## 当前项目问题诊断
- 当前项目直接生成 `60 x 10` 的连续轨迹张量，模型容易把逐帧噪声学成“运动”。
- 位置、大小、旋转、透明度被拆成四条独立链路，融合时缺少统一的动作结构约束。
- 导出阶段再做曲线拟合，会把前面生成的局部抖动继续放大成可见失真。

## V2 主方案
- 用单层 `sprite` 的 `MotionProgram` 直接替换旧的 `infer-global`。
- 新链路是：`prompt -> MotionProgram -> 60帧轨迹 -> intermediate JSON -> Mars JSON`。
- `MotionProgram` 只保留最小必要信息：
  - `base_state`
  - `events`
  - 每个 event 的 `channel / primitive / timing / params`

## 这次实现的边界
- 只支持单层 `sprite`
- 固定 60 帧
- 旧四维训练命令保留，但新的全局推理默认走 Motion Program
- `--smooth-window` 仅保留为兼容参数，不再参与核心生成

## 落地模块
- `src/motion_program/schema.py`
- `src/motion_program/compiler.py`
- `src/motion_program/renderer.py`
- `src/motion_program/dataset.py`
- `src/motion_program/model.py`
- `src/motion_program/train.py`
- `src/motion_program/infer.py`

## 对应 CLI
- `preprocess-motion-program`
- `train-motion-program`
- `infer-global`（已切换到 Motion Program v2）
