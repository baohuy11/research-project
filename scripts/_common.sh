# Shared helpers, sourced by the other scripts (not meant to be run directly).

PYTHON=${PYTHON:-python}
MIN_FREE_MIB=${MIN_FREE_MIB:-20000}  # ~16.6 GB bf16 weights for the 7B/8B models + activations

# check_gpu_free <gpu index>...
#   Abort if any listed GPU has less than MIN_FREE_MIB free. SKIP_GPU_CHECK=1 disables it.
check_gpu_free() {
    if [[ ${SKIP_GPU_CHECK:-0} == 1 ]]; then
        return 0
    fi
    if ! command -v nvidia-smi >/dev/null; then
        echo "ERROR: nvidia-smi not found; is this the GPU machine?" >&2
        exit 1
    fi
    local gpu free bad=0
    for gpu in $(printf '%s\n' "$@" | sort -u); do
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
        if [[ -z $free ]]; then
            echo "ERROR: could not read free memory of GPU $gpu" >&2
            exit 1
        fi
        if ((free < MIN_FREE_MIB)); then
            echo "ERROR: GPU $gpu has only ${free} MiB free; need >= ${MIN_FREE_MIB} MiB." >&2
            bad=1
        else
            echo "GPU $gpu: ${free} MiB free"
        fi
    done
    if ((bad)); then
        echo "Processes currently holding GPU memory:" >&2
        nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv >&2
        echo "Stop them first (e.g. a vLLM server), or set MIN_FREE_MIB / SKIP_GPU_CHECK=1 if you know it fits." >&2
        exit 1
    fi
}
