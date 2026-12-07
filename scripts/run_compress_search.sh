#!/usr/bin/env bash
# EvoPress quantization / unstructured-sparsity search with FastEvo instrumentation (RTX 5090).
#   [RUN_TAG=tag] [GENERATIONS=n] scripts/run_compress_search.sh {quant|prune} SEED [extra FastEvo flags...]
# Search settings are EvoPress's defaults (run_quant_search.sh / run_prune_search.sh); test-set evaluation
# only at the end. Output: runs/<type>/<RUN_TAG>/seed_<SEED>/{log.jsonl,stdout.log,config.txt}
set -euo pipefail
cd "$(dirname "$0")/.."
TYPE=$1; SEED=$2; shift 2
RUN_TAG=${RUN_TAG:-baseline}
DB=/home/apardesh/Workspace/TinyML-Project/databases
OUT_DIR="runs/$TYPE/$RUN_TAG/seed_$SEED"
mkdir -p "$OUT_DIR"
COMMON=(--model_name_or_path mistralai/Mistral-7B-v0.3 --calibration_data fineweb_edu
        --calibration_tokens 524288 --calibration_sequence_length 8192
        --eval_datasets fineweb_edu wikitext2 c4 --eval_tokens 524288 --eval_sequence_length 8192
        --eval_every 1000000 --no_eval --fitness_fn kl --dtype float16 --attn_implementation sdpa
        --seed "$SEED" --log_jsonl "$OUT_DIR/log.jsonl" --save_config "$OUT_DIR/config.txt")
if [ "$TYPE" = quant ]; then
    GENERATIONS=${GENERATIONS:-150}
    ARGS=(evo_quant_search.py --quant_weights_path $DB/gptq/Mistral-7B-v0.3/3bit --target_bitwidth 3
          --generations "$GENERATIONS" --offspring 128 --survivors_per_selection 16 4 1
          --tokens_per_selection 2048 16384 131072)
elif [ "$TYPE" = prune ]; then
    GENERATIONS=${GENERATIONS:-400}
    ARGS=(evo_prune_search.py --sparse_weights_path $DB/sparsegpt
          --generations "$GENERATIONS" --offspring 64 --survivors_per_selection 8 2 1
          --tokens_per_selection 2048 16384 65536)
else
    echo "unknown type $TYPE"; exit 2
fi
echo "type=$TYPE tag=$RUN_TAG seed=$SEED generations=$GENERATIONS extra=$* -> $OUT_DIR"
TQDM_DISABLE=1 ../.venv/bin/python "${ARGS[@]}" "${COMMON[@]}" "$@" > "$OUT_DIR/stdout.log" 2>&1
