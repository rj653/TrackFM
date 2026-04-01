#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash train.sh
#   bash train.sh position
#   DEVICE=cuda EPOCHS=50 bash train.sh all
#   POSITION_MODE=ddpm ROTATION_MODE=flowmatch bash train.sh
#
# Environment overrides:
#   DEVICE            default: cuda
#   KEYFRAME_DIR      default: data/dataset/keyframe
#   DIMENSION_CSV     default: data/dataset/prompts/img_prompt_dimensions.csv
#   DATA_ROOT_DIR     default: data
#   CHECKPOINT_ROOT_DIR default: checkpoints/trajectory_models
#   TEXT_ENCODER      default: BAAI/bge-base-zh-v1.5
#   EPOCHS            default: 100
#   BATCH_SIZE        default: 32
#   LEARNING_RATE     default: 3e-4
#   CFG_SCALE         default: 3.0
#   CFG_DROPOUT       default: 0.1
#   LR_SCHEDULER      default: polynomial
#   LR_WARMUP_STEPS   default: 500
#   MAX_GRAD_NORM     default: 1.0
#   GRADIENT_CHECKPOINTING default: 0
#   USE_EMA           default: 1
#   EMA_DECAY         default: 0.999
#   PREPROCESS        default: 1
#   POSITION_MODE     default: ddpm
#   SIZE_MODE         default: ddpm
#   ROTATION_MODE     default: ddpm
#   OPACITY_MODE      default: ddpm

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

TARGET="${1:-all}"
CLI=(uv run python ./main.py)

DEVICE="${DEVICE:-cuda}"  # cuda | cpu
KEYFRAME_DIR="${KEYFRAME_DIR:-data/dataset/keyframe}"  # raw keyframe json directory
DIMENSION_CSV="${DIMENSION_CSV:-data/dataset/prompts/img_prompt_dimensions.csv}"  # split-prompt csv
DATA_ROOT_DIR="${DATA_ROOT_DIR:-data}"  # root containing prepared_position/prepared_size/prepared_rotation/prepared_opacity
CHECKPOINT_ROOT_DIR="${CHECKPOINT_ROOT_DIR:-checkpoints/trajectory_models}"  # root containing position/size/rotation/opacity model dirs
TEXT_ENCODER="${TEXT_ENCODER:-BAAI/bge-base-zh-v1.5}"  # any HF text encoder path supported by AutoTokenizer/AutoModel
EPOCHS="${EPOCHS:-100}"  # positive integer, e.g. 50 100 200
BATCH_SIZE="${BATCH_SIZE:-32}"  # positive integer, e.g. 8 16 32 64
LEARNING_RATE="${LEARNING_RATE:-3e-4}"  # positive float, e.g. 5e-5 1e-4 3e-4
CFG_SCALE="${CFG_SCALE:-3.0}"  # non-negative float, e.g. 0.0 2.0 3.0
CFG_DROPOUT="${CFG_DROPOUT:-0.1}"  # float in [0,1], e.g. 0.0 0.1 0.15
LR_SCHEDULER="${LR_SCHEDULER:-polynomial}"  # cosine | linear | constant | constant_with_warmup | polynomial | cosine_with_restarts
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-500}"  # non-negative integer
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"  # positive float, e.g. 0.5 1.0
MIN_SNR_GAMMA="${MIN_SNR_GAMMA:-5.0}"  # positive float for DDPM min-SNR weighting; ignored by flowmatch
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"  # 0 | 1
USE_EMA="${USE_EMA:-1}"  # 0 | 1
EMA_DECAY="${EMA_DECAY:-0.999}"  # float in (0,1), e.g. 0.999 0.9999
PREPROCESS="${PREPROCESS:-1}"  # 0 | 1
if [[ "$GRADIENT_CHECKPOINTING" == "1" ]]; then
  GRADIENT_CHECKPOINTING_FLAG="--gradient-checkpointing"
else
  GRADIENT_CHECKPOINTING_FLAG="--no-gradient-checkpointing"
fi
if [[ "$USE_EMA" == "1" ]]; then
  USE_EMA_FLAG="--use-ema"
else
  USE_EMA_FLAG="--no-use-ema"
fi

POSITION_MODE="${POSITION_MODE:-ddpm}"  # ddpm | flowmatch
SIZE_MODE="${SIZE_MODE:-ddpm}"  # ddpm | flowmatch
ROTATION_MODE="${ROTATION_MODE:-ddpm}"  # ddpm | flowmatch
OPACITY_MODE="${OPACITY_MODE:-ddpm}"  # ddpm | flowmatch

run() {
  echo "+ $*"
  "$@"
}

maybe_preprocess() {
  local dim="$1"
  if [[ "$PREPROCESS" == "1" ]]; then
    run "${CLI[@]}" "preprocess-${dim}" \
      --json-dir "$KEYFRAME_DIR" \
      --dimension-csv "$DIMENSION_CSV" \
      --data-root-dir "$DATA_ROOT_DIR"
  fi
}

train_dimension() {
  local dim="$1"
  local mode_var="${dim^^}_MODE"
  maybe_preprocess "$dim"
  run "${CLI[@]}" "train-${dim}" \
    --json-dir "$KEYFRAME_DIR" \
    --dimension-csv "$DIMENSION_CSV" \
    --data-root-dir "$DATA_ROOT_DIR" \
    --checkpoint-root-dir "$CHECKPOINT_ROOT_DIR" \
    --device "$DEVICE" \
    --text-encoder "$TEXT_ENCODER" \
    --training-mode "${!mode_var}" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LEARNING_RATE" \
    --cfg-scale "$CFG_SCALE" \
    --cfg-dropout "$CFG_DROPOUT" \
    --lr-scheduler "$LR_SCHEDULER" \
    --lr-warmup-steps "$LR_WARMUP_STEPS" \
    --max-grad-norm "$MAX_GRAD_NORM" \
    --min-snr-gamma "$MIN_SNR_GAMMA" \
    "$GRADIENT_CHECKPOINTING_FLAG" \
    "$USE_EMA_FLAG" \
    --ema-decay "$EMA_DECAY"
}

case "$TARGET" in
  all)
    train_dimension position
    train_dimension size
    train_dimension rotation
    train_dimension opacity
    ;;
  position)
    train_dimension position
    ;;
  size)
    train_dimension size
    ;;
  rotation)
    train_dimension rotation
    ;;
  opacity)
    train_dimension opacity
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    echo "Expected one of: all, position, size, rotation, opacity" >&2
    exit 1
    ;;
esac
