#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

show_usage() {
  cat <<'EOF'
Usage:
  bash ./run_main.sh help
  bash ./run_main.sh preprocess-position [extra args]
  bash ./run_main.sh preprocess-size [extra args]
  bash ./run_main.sh preprocess-rotation [extra args]
  bash ./run_main.sh preprocess-opacity [extra args]
  bash ./run_main.sh train-position [extra args]
  bash ./run_main.sh train-size [extra args]
  bash ./run_main.sh train-rotation [extra args]
  bash ./run_main.sh train-opacity [extra args]
  bash ./run_main.sh infer-position "<prompt>" [extra args]
  bash ./run_main.sh infer-size "<prompt>" [extra args]
  bash ./run_main.sh infer-rotation "<prompt>" [extra args]
  bash ./run_main.sh infer-opacity "<prompt>" [extra args]
  bash ./run_main.sh infer-global "<prompt>" [extra args]
EOF
}

COMMAND="${1:-help}"
shift || true

case "$COMMAND" in
  help|--help|-h)
    show_usage
    ;;

  preprocess-position|preprocess-size|preprocess-rotation|preprocess-opacity)
    exec uv run python ./main.py "$COMMAND" "$@"
    ;;

  train-position|train-size|train-rotation|train-opacity)
    exec uv run python ./main.py "$COMMAND" "$@"
    ;;

  infer-position)
    PROMPT="$1"
    shift
    exec uv run python ./main.py infer-position "$PROMPT" "$@"
    ;;

  infer-size)
    PROMPT="$1"
    shift
    exec uv run python ./main.py infer-size "$PROMPT" "$@"
    ;;

  infer-rotation)
    PROMPT="$1"
    shift
    exec uv run python ./main.py infer-rotation "$PROMPT" "$@"
    ;;

  infer-opacity)
    PROMPT="$1"
    shift
    exec uv run python ./main.py infer-opacity "$PROMPT" "$@"
    ;;

  infer-global)
    PROMPT="$1"
    shift
    exec uv run python ./main.py infer-global "$PROMPT" "$@"
    ;;

  *)
    exec uv run python ./main.py "$COMMAND" "$@"
    ;;
esac
