#!/usr/bin/env bash
# GPTQ database for the quantization search on one RTX 5090 (FastEvo).
# Same settings as run_gptq.sh except: 1 GPU, sdpa attention, 2M calibration tokens instead of 8M
# (the database is shared by every search we compare, so its quality does not bias the comparison).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin
SAVE_DIR=${SAVE_DIR:-/home/apardesh/Workspace/TinyML-Project/databases/gptq}
mkdir -p "$SAVE_DIR"
$PY/torchrun --nnodes=1 --nproc-per-node=1 --master_port 29501 quant.py \
    --model_name_or_path mistralai/Mistral-7B-v0.3 \
    --quantizable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj)$' \
    --pre_block_modules model.embed_tokens \
    --block_modules model.layers \
    --post_block_modules model.norm lm_head \
    --calibration_data fineweb_edu \
    --calibration_tokens 2097152 \
    --calibration_sequence_length 8192 \
    --bitwidth_options 2 3 4 5 6 \
    --calibration_bitwidth 3 \
    --group_size 128 \
    --perchannel \
    --low_cpu_mem_usage \
    --cpu_offload_modules \
    --cpu_offload_activations \
    --verbose \
    --dtype float16 \
    --attn_implementation sdpa \
    --save_dir "$SAVE_DIR"
