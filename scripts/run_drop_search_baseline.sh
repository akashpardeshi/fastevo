#!/usr/bin/env bash
# FastEvo baseline: EvoPress depth pruning with the paper's hyperparameters
# (scripts/run_drop_search.sh), plus local JSONL logging of search cost.
# Usage: scripts/run_drop_search_baseline.sh <sparsity> <seed> [model]
#   e.g. scripts/run_drop_search_baseline.sh 0.25 0
set -euo pipefail

SPARSITY=${1:?sparsity, e.g. 0.25}
SEED=${2:?seed}
MODEL=${3:-mistralai/Mistral-7B-v0.3}
NUM_BLOCKS=32

SEQUENCE_LENGTH=8192
CALIB_TOKENS=131072
GENERATIONS=$(awk "BEGIN {k=$SPARSITY*$NUM_BLOCKS; print int(k*($NUM_BLOCKS-k)/1.5)}")  # k(n-k)/1.5

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# Pass a hub id (e.g. mistralai/Mistral-7B-v0.3), not a snapshot path, so the run dir gets the model name
OUT_DIR="$REPO_DIR/runs/baseline/$(basename "$MODEL")/sparsity_${SPARSITY}/seed_${SEED}"
mkdir -p "$OUT_DIR"
echo "sparsity=$SPARSITY seed=$SEED generations=$GENERATIONS -> $OUT_DIR"

cd "$REPO_DIR"
TQDM_DISABLE=1 python evo_drop_search.py \
    --model_name_or_path "$MODEL" \
    --sparsity "$SPARSITY" \
    --calibration_data fineweb_edu \
    --calibration_tokens $CALIB_TOKENS \
    --calibration_sequence_length $SEQUENCE_LENGTH \
    --eval_every 5 \
    --eval_datasets fineweb_edu wikitext2 c4 \
    --eval_sequence_length $SEQUENCE_LENGTH \
    --population_size 1 \
    --generations "$GENERATIONS" \
    --offspring 32 \
    --initially_generated 64 \
    --initial_tokens 2048 \
    --survivors_per_selection 2 1 \
    --tokens_per_selection 2048 32768 \
    --fitness_fn kl \
    --use_fast_tokenizer \
    --dtype float16 \
    --attn_implementation sdpa \
    --seed "$SEED" \
    --drop_config_dir "$OUT_DIR" \
    --log_jsonl "$OUT_DIR/log.jsonl" \
    > "$OUT_DIR/stdout.log" 2>&1
