#!/usr/bin/env bash
# Single-pass VRR for 5 models x 3 datasets, one job queue per GPU (2x RTX 3090).
#
#   bash scripts/run_vrr_all.sh                      # full datasets
#   MAX_SAMPLES=20 bash scripts/run_vrr_all.sh       # quick smoke test first
#   GPU_A=0 GPU_B=0 bash scripts/run_vrr_all.sh      # both queues on one GPU (runs concurrently!)
#   nohup bash scripts/run_vrr_all.sh > logs/run_vrr_all.out 2>&1 &   # survive SSH disconnects
#
# Prerequisites: bash scripts/setup_env.sh  and  bash scripts/download_data.sh
# Needs transformers >= 5 (the VRR hook relies on Qwen2.5-VL calling plain apply_rotary_pos_emb).
#
# Outputs: results/vrr/<dataset>/<model>_<split>_n<N>_s<seed>/{samples.jsonl,meta.json}
# Logs:    $LOG_DIR/<model>_<dataset>.log

set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

DATASETS=(whatifvis hallusionbench pmc_vqa)

# Queues balanced by model size (7B+1B vs 8B+3B+2B).
QUEUE_A=(Qwen/Qwen2.5-VL-7B-Instruct OpenGVLab/InternVL3-1B-hf)
QUEUE_B=(OpenGVLab/InternVL3-8B-hf Qwen/Qwen2.5-VL-3B-Instruct OpenGVLab/InternVL3-2B-hf)

GPU_A=${GPU_A:-0}
GPU_B=${GPU_B:-1}
SEED=${SEED:-0}
MAX_SAMPLES=${MAX_SAMPLES:-}                 # empty = all samples
QWEN_MAX_PIXELS=${QWEN_MAX_PIXELS:-1003520}  # 1280*28*28 -> at most 1280 visual tokens
LOG_DIR=${LOG_DIR:-logs/vrr}

mkdir -p "$LOG_DIR"
check_gpu_free "$GPU_A" "$GPU_B"

run_queue() {
    local gpu=$1
    shift
    local failed=0 model ds log
    for model in "$@"; do
        for ds in "${DATASETS[@]}"; do
            local extra=()
            [[ $model == Qwen/* ]] && extra+=(--max_pixels "$QWEN_MAX_PIXELS")
            [[ -n $MAX_SAMPLES ]] && extra+=(--max_samples "$MAX_SAMPLES")
            log="$LOG_DIR/${model##*/}_${ds}.log"
            echo "[gpu $gpu] start  ${model##*/} / $ds  (log: $log)"
            if CUDA_VISIBLE_DEVICES=$gpu "$PYTHON" -m utils.eval.run_vrr \
                --dataset "$ds" \
                --model_id "$model" \
                --device_map cuda:0 \
                --seed "$SEED" \
                ${extra[@]+"${extra[@]}"} >"$log" 2>&1; then
                echo "[gpu $gpu] done   ${model##*/} / $ds"
            else
                echo "[gpu $gpu] FAILED ${model##*/} / $ds  (see $log)"
                failed=$((failed + 1))
            fi
        done
    done
    return "$failed"
}

run_queue "$GPU_A" "${QUEUE_A[@]}" &
pid_a=$!
run_queue "$GPU_B" "${QUEUE_B[@]}" &
pid_b=$!

wait "$pid_a"
fail_a=$?
wait "$pid_b"
fail_b=$?

echo "finished: $fail_a failed run(s) on gpu $GPU_A, $fail_b on gpu $GPU_B"
exit $((fail_a + fail_b > 0))
