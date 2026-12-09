#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -x
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID}"
export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
py="${GPU_V1_PYTHON:-python}"
for attempt in $(seq 1 240); do
    if grep -q '"held_enrichment": true' data/test.json 2>/dev/null; then break; fi
    sleep 3
done
grep -q '"held_enrichment": true' data/test.json
"$py" external_eval.py prepare
sha256sum data/official_sceneGraphs.zip data/controlled_a.tar.gz data/controlled_images_dataset.json "${GPU_V1_SUGAR_DIR:-data/sugarcrepe_pp}/swap_att.json" > data_source_hashes.txt
for attempt in $(seq 1 360); do
    if [[ -s run/formal_training.json ]]; then break; fi
    sleep 3
done
test -s run/formal_training.json
"$py" gpu_v1.py freeze
"$py" gpu_v1.py encode test
"$py" gpu_v1.py test
"$py" external_eval.py test
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
date -u +'%Y-%m-%dT%H:%M:%SZ' > run/complete.utc