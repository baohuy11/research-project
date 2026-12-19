#!/usr/bin/env bash
# Install the Python requirements into the ACTIVE environment and check it can run VRR.
#
#   conda activate research
#   bash scripts/setup_env.sh            # install + check
#   CHECK_ONLY=1 bash scripts/setup_env.sh

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

echo "python: $(command -v "$PYTHON")"
if [[ ${CHECK_ONLY:-0} != 1 ]]; then
    "$PYTHON" -m pip install -r requirements.txt
fi

"$PYTHON" - <<'EOF'
import importlib

import torch
import transformers

print(f"torch {torch.__version__} (CUDA build {torch.version.cuda}), transformers {transformers.__version__}")

major = int(transformers.__version__.split(".")[0])
assert major >= 5, (
    f"transformers {transformers.__version__} is too old: the VRR hook needs >= 5 "
    "(older Qwen2.5-VL uses apply_multimodal_rotary_pos_emb, which the hook does not handle)"
)
for mod in (
    "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl",  # Qwen2.5-VL text attention
    "transformers.models.qwen2.modeling_qwen2",  # InternVL3 language model
):
    assert hasattr(importlib.import_module(mod), "apply_rotary_pos_emb"), f"{mod} has no apply_rotary_pos_emb"

assert torch.cuda.is_available(), "CUDA not available to torch"
n = torch.cuda.device_count()
for i in range(n):
    free, total = torch.cuda.mem_get_info(i)
    print(f"cuda:{i} {torch.cuda.get_device_name(i)}  free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
assert torch.cuda.is_bf16_supported(), "bf16 not supported on this GPU"

for pkg in ("accelerate", "datasets", "huggingface_hub", "PIL", "torchvision"):
    importlib.import_module(pkg)
print("environment OK")
EOF
