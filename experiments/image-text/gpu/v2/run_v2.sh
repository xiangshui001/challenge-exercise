#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -x
: "${CUDA_VISIBLE_DEVICES:?Assign one BF16 GPU}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
py="${GPU_V2_PYTHON:-python}"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
"$py" pilot.py train
"$py" pilot.py freeze
"$py" encode_regions.py test
"$py" pilot.py test
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
date -u '+%Y-%m-%dT%H:%M:%SZ' > run/complete.utc