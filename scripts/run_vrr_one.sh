#!/usr/bin/env bash
# One model on one dataset.
#
#   bash scripts/run_vrr_one.sh <model_id> <dataset> [extra run_vrr args...]
#   bash scripts/run_vrr_one.sh Qwen/Qwen2.5-VL-3B-Instruct hallusionbench --max_samples 20
#   GPU=1 bash scripts/run_vrr_one.sh OpenGVLab/InternVL3-8B-hf pmc_vqa
#
# dataset: whatifvis | hallusionbench | pmc_vqa

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

if [[ $# -lt 2 ]]; then
    sed -n '2,9p' "$0"
    exit 1
fi
MODEL=$1
DATASET=$2
shift 2

GPU=${GPU:-0}
SEED=${SEED:-0}
QWEN_MAX_PIXELS=${QWEN_MAX_PIXELS:-1003520}  # 1280*28*28 -> at most 1280 visual tokens
LOG_DIR=${LOG_DIR:-logs/vrr}
mkdir -p "$LOG_DIR"

check_gpu_free "$GPU"

extra=()
[[ $MODEL == Qwen/* ]] && extra+=(--max_pixels "$QWEN_MAX_PIXELS")

log="$LOG_DIR/${MODEL##*/}_${DATASET}.log"
echo "GPU $GPU: ${MODEL##*/} / $DATASET  (log: $log)"
CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" -m utils.eval.run_vrr \
    --dataset "$DATASET" \
    --model_id "$MODEL" \
    --device_map cuda:0 \
    --seed "$SEED" \
    ${extra[@]+"${extra[@]}"} \
    "$@" 2>&1 | tee "$log"
