#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${1:-vision_cnn}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

export RESULT_FILE="$ROOT_DIR/files/analysis/loss.csv"
export RESULT_FILE_TEST="$ROOT_DIR/files/analysis/benchmark.csv"
export DEBUG_FILE="$ROOT_DIR/files/debug/training_error.txt"

mkdir -p "$ROOT_DIR/files/analysis" "$ROOT_DIR/files/debug"

python3 "$SCRIPT_DIR/train_cnn.py" "$RUN_NAME" 2>>"$DEBUG_FILE" | cat