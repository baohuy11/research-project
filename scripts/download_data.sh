#!/usr/bin/env bash
# Download WhatIfVis, HallusionBench and PMC-VQA (test-clean) into $DATA_DIR.
#
#   bash scripts/download_data.sh                          # all three -> data/
#   bash scripts/download_data.sh --dataset pmc_vqa        # extra args go to utils.download_data
#   DATA_DIR=/mnt/big/data bash scripts/download_data.sh
#
# Disk: WhatIfVis ~small, HallusionBench ~0.5 GB, PMC-VQA 2,000 images (but it streams
# through up to ~8 GB of the mirror's test split to find them; nothing else is kept).
# Re-running is safe: finished downloads and saved images are reused.

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

DATA_DIR=${DATA_DIR:-data}

if [[ $# -eq 0 ]]; then
    set -- --dataset all
fi
"$PYTHON" -m utils.download_data --data_dir "$DATA_DIR" "$@"
