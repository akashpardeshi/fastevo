"""Bitwise-exactness test for the prefix cache (needs a GPU and the model weights).

    python tests/test_prefix_cache.py [--model mistralai/Mistral-7B-v0.3] [--trials 20]

Checks, on real text and random depth-pruning configurations:
  1. logits from the cache started at every block k == full model(...).logits for the reference config
  2. KL from the cache == compute_kl_div (full forward) for mutated offspring, starting at their first changed block
"""

import argparse
import copy
import os
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_drop_search import load_states  # noqa: E402
from src.data_utils import get_data  # noqa: E402
from src.metrics import compute_kl_div  # noqa: E402
from src.model_utils import dummy_initialize, get_attn_layer_name, get_layers, get_mlp_layer_name  # noqa: E402
from src.prefix_cache import PrefixCache, first_changed_block  # noqa: E402


def random_state(n, k):
    state = {"attn": [False] * n, "mlp": [False] * n}
    for t in ("attn", "mlp"):
        for i in random.sample(range(n), k):
            state[t][i] = True
    return state


def mutate(state, n):
    child = copy.deepcopy(state)
    for _ in range(random.randint(1, 3)):
        t = random.choice(["attn", "mlp"])
        on = random.choice([i for i in range(n) if not child[t][i]])
        off = random.choice([i for i in range(n) if child[t][i]])
        child[t][on], child[t][off] = True, False
    return child


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--num_seqs", type=int, default=2)
    args = p.parse_args()
    random.seed(0)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.float16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    data = get_data("wikitext2", args.num_seqs * args.seq_len, args.seq_len, tok, train=True)

    with torch.no_grad():
        targets = [model(x.cuda()).logits.cpu() for x in data]

    layers = get_layers(model)
    n = len(layers)
    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))
    cache = PrefixCache(model)

    # 1. Every start block reproduces the full-forward logits of the reference config
    reference = random_state(n, n // 4)
    load_states(model, layers, reference, False)
    cache.build(data)
    worst = 0.0
    with torch.no_grad():
        for i, x in enumerate(data):
            full = model(x.cuda()).logits
            store, kw = cache.entries[i]
            for k in range(n):
                part = cache._run(store[k], kw, k)
                if not torch.equal(full, part):
                    worst = max(worst, (full - part).abs().max().item())
    print(f"[1] logits from every start block: {'BITWISE EQUAL' if worst == 0 else f'max abs diff {worst:.3e}'}")
    ok = worst == 0

    # 2. Offspring KL via cache == full compute_kl_div, plus the reference's own fitness
    load_states(model, layers, reference, False)
    ref_kl_cache = cache.build(data, targets)
    ref_kl_full = compute_kl_div(model, data, targets)
    print(f"[2] reference KL: cache {ref_kl_cache!r} vs full {ref_kl_full!r}")
    ok &= ref_kl_cache == ref_kl_full
    mismatches, starts = 0, []
    for _ in range(args.trials):
        child = mutate(reference, n)
        start = first_changed_block(child, reference, False)
        starts.append(start)
        load_states(model, layers, child, False)
        kl_cache = cache.kl_from(start, targets)
        kl_full = compute_kl_div(model, data, targets)
        if kl_cache != kl_full:
            mismatches += 1
            print(f"    mismatch start={start}: {kl_cache!r} vs {kl_full!r}")
    print(f"[2] offspring KL: {args.trials - mismatches}/{args.trials} bitwise equal; start blocks {sorted(starts)}")
    print(f"    mean fraction of blocks skipped: {sum(starts) / (len(starts) * n):.3f}")
    ok &= mismatches == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
