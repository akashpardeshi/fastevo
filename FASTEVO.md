# FastEvo

Class project improving the search in EvoPress (Sieberling et al., ICML 2025).
This repo is built on the official EvoPress code; see `README.md` for the upstream docs.

## Branches

| Branch | Purpose |
|---|---|
| `main` | Upstream EvoPress, unmodified (tracks `upstream/main`). |
| `fastevo` | Our integration branch: baseline instrumentation + merged features. |
| `feat/<name>` | One per idea (e.g. `feat/prefix-cache`), merged into `fastevo`. |

New methods go behind **command-line flags** (e.g. `--prefix_cache`, `--search sa`), not separate
long-lived branches. Then the baseline and our method run from the same commit and differ only in the
flag, which keeps comparisons fair.

## Environment

See `requirements-fastevo.txt`. Summary: PyTorch 2.11 + CUDA 12.8 (needed for the RTX 5090),
`transformers==4.43.4` kept at the upstream pin, `--attn_implementation sdpa`.

## Running the baseline

```bash
scripts/run_drop_search_baseline.sh 0.25 0 mistralai/Mistral-7B-v0.3   # <sparsity> <seed> [model]
python analysis/plot_convergence.py runs/baseline/Mistral-7B-v0.3/sparsity_0.25 \
    --out analysis/figs/mistral_0.25.png --paper wikitext2=8.66 c4=12.04 fineweb_edu=9.92
```

The run script uses the paper's depth-pruning hyperparameters (`scripts/run_drop_search.sh`) and writes
`runs/baseline/<model>/sparsity_<s>/seed_<k>/{log.jsonl,layer_drop_config.txt,stdout.log}`.

`--log_jsonl` (added to `evo_drop_search.py`) writes one record per generation:

- `search_time_s`: wall-clock of the search, **excluding** the periodic test-set evaluation
- `eval_time_s`: cumulative time spent on that evaluation
- `tokens_forwarded`, `candidate_evals`: search cost counters (fitness evaluations only)
- `train_fitness`: KL of the current parent on that generation's random minibatch
- `ppl_eval/*`: test perplexities (every `--eval_every` generations)
- `parent`: current configuration

A `setup` record holds the one-time cost of computing the target logits.

## Reproduction status (RTX 5090)

Depth pruning, Mistral-7B-v0.3, eval sequence length 8192:

| | WikiText-2 | C4 | FineWeb-Edu |
|---|---|---|---|
| Dense, paper | 4.82 | 7.72 | 6.41 |
| Dense, ours | 4.82 | 7.72 | 6.47 |
| 25% (8 blocks), paper Table 12 | 8.66 | 12.04 | 9.92 |
| 25%, our search (seed 0) | 8.66 | 12.04 | 10.14 |

- The seed-0 search converged to exactly the shipped `drop_configs/Mistral-7B-v0.3/0.25` config.
  128 generations: 32.7 min search time (80 min including eval), 4,544 candidate evaluations,
  21.1M tokens forwarded. Test perplexity is converged after about 15–20 min.
- The FineWeb-Edu offset shows up in the dense model too, so it is eval-data drift (the hub dataset changed
  since the paper), not a search difference. Compare FineWeb-Edu numbers only against our own runs.
- Shipped configs: 25% and 50% match Table 12 exactly. The 12.5% and 37.5% files are whole-block
  (`attn+mlp`) configs: 12.5% matches the "EvoPress (Attn.+MLP)" row, and 37.5% matches no row (27.01 / 28.19).
  Logs are in `runs/step1`, `runs/step2`.

### TODO

- [ ] Baseline seeds 1–4 at 25% (GPU must be otherwise idle for clean timings)
- [ ] Llama-3-8B checks once HF access is granted
- [ ] Profile one generation (layers vs. lm_head+KL vs. CPU→GPU logits transfer vs. Python)
