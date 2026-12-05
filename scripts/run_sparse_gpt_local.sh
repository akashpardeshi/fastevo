#!/usr/bin/env bash
# SparseGPT database for the unstructured-sparsity search on one RTX 5090 (FastEvo).
# Same settings as run_sparse_gpt.sh except: 1 GPU, sdpa attention, 2M calibration tokens instead of 8M
# (the database is shared by every search we compare, so its quality does not bias the comparison).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin
SAVE_DIR=${SAVE_DIR:-/home/apardesh/Workspace/TinyML-Project/databases/sparsegpt}
mkdir -p "$SAVE_DIR"
$PY/torchrun --nnodes=1 --nproc-per-node=1 --master_port 29502 prune.py \
    --model_name_or_path mistralai/Mistral-7B-v0.3 \
    --prunable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj)$' \
    --pre_block_modules model.embed_tokens \
    --block_modules model.layers \
    --calibration_data fineweb_edu \
    --calibration_tokens 2097152 \
    --calibration_sequence_length 8192 \
    --sparsity 0.7 \
    --weights_diff 1000000 \
    --num_levels 8 \
    --low_cpu_mem_usage \
    --cpu_offload_modules \
    --cpu_offload_activations \
    --verbose \
    --attn_implementation sdpa \
    --dtype float16 \
    --save_dir "$SAVE_DIR"
