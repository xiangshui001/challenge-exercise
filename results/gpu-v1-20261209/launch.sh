#!/usr/bin/env bash
set -euo pipefail
set -x
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID}"
export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
py="${GPU_V1_PYTHON:-python}"
mkdir -p run
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
"$py" gpu_v1.py interface
for split in train val; do
    for attempt in $(seq 1 240); do
        if [[ -s "data/$split.json" ]]; then break; fi
        sleep 3
    done
    test -s "data/$split.json"
    "$py" gpu_v1.py encode "$split"
done
"$py" gpu_v1.py smoke
"$py" gpu_v1.py train