# 替代架构与 Refinement 模块说明

## 1. 为什么不再把 diffusion 当主路线
对当前任务而言，diffusion 的问题不是“不够强”，而是目标不匹配：
- 它更擅长高维连续分布建模
- 但当前任务更需要低维、可控、可编辑的动作程序
- 用 diffusion 直接生成逐帧轨迹，天然容易出现抖动、局部噪声、跨维不一致

因此更合理的判断是：
- diffusion 可以作为辅助手段
- 但不适合作为主表示层和主生成层

## 2. 三种更适合的替代架构

### 2.1 Slot / Event-based Motion Program
结构：

`prompt -> text encoder -> fixed slots -> channel/primitive/timing/params`

优点：
- 最稳
- 最可控
- 最适合当前单层 sprite + 60 帧任务

缺点：
- 表达能力依赖 primitive 集合设计

结论：
- 当前项目最推荐

### 2.2 Retrieval + Edit
结构：

`prompt -> retrieve nearest motion template -> edit delta -> renderer`

优点：
- 稳定性最好
- 数据需求低
- 非常适合高重复动作语义

缺点：
- 模板覆盖面决定上限
- 创造性弱于纯生成

结论：
- 如果数据不大，这条路线非常实用

### 2.3 Autoregressive Program Tokens
结构：

`prompt -> transformer decoder -> program tokens -> decode`

优点：
- 最接近 OmniLottie
- 多层扩展能力最强

缺点：
- 设计和训练最复杂
- 需要更强的数据和工程基础

结论：
- 适合作为中长期路线，不适合第一轮主改造

## 3. 什么是 refinement 模块
refinement 不是“重新生成一遍动画”，而是：

在粗生成结果已经大致正确的前提下，做小范围、受约束的修正。

## 4. refinement 可以修什么
- timing 偏差
- 幅度偏差
- 旋转角度不自然
- 闪烁频率不对
- 参数超范围

## 5. 对当前项目最适合的 refinement 形式

### 最推荐：参数级 refinement
不要 refine 60 帧本身，而是 refine：
- `start_frame / end_frame`
- `vec_a / vec_b`
- `scalar_a / scalar_b`

然后重新渲染 60 帧。

优点：
- 不会重新引入逐帧噪声
- 可解释
- 可加 hard constraint

### 次选：轨迹级 refinement
即：

`coarse trajectory -> residual predictor -> refined trajectory`

缺点：
- 又回到逐帧修补
- 很容易把 jitter 再带回来

结论：
- 能不用就不用

## 6. 建议的最终组合
更适合当前项目的组合是：

`主生成器（Motion Program）`
-> `参数 refinement`
-> `确定性 renderer`
-> `constraint projector`

其中：
- refinement 负责小修正
- renderer 负责把程序还原为 60 帧
- projector 负责硬约束，例如：
  - `size > 0`
  - `opacity in [0,1]`
  - `rotation continuity`
  - `timing legality`

## 7. 总结
- 当前项目最适合的主架构：`Slot / Event-based Motion Program`
- 如果追求稳定且数据有限：`Retrieval + Edit`
- 长期目标：`Autoregressive Program Tokens`
- refinement 最适合做参数修正器，而不是逐帧修正器
