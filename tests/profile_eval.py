"""Time the components of one KL fitness evaluation (baseline path vs. prefix-cache path).

    python tests/profile_eval.py [--model mistralai/Mistral-7B-v0.3] [--seq_len 8192]
"""

import argparse
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_drop_search import load_states  # noqa: E402
from src.data_utils import get_data  # noqa: E402
from src.metrics import kl_accumulate  # noqa: E402
from src.model_utils import dummy_initialize, get_attn_layer_name, get_layers, get_mlp_layer_name  # noqa: E402
from src.prefix_cache import PrefixCache  # noqa: E402


def timed(fn, reps):
    fn()  # warmup
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
    p.add_argument("--seq_len", type=int, default=8192)
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    random.seed(0)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.float16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    x = get_data("wikitext2", args.seq_len, args.seq_len, tok, train=True)[0]
    with torch.no_grad():
        target = model(x.cuda()).logits.cpu()  # stored on CPU like evo_drop_search
    target_pinned = target.pin_memory()

    layers = get_layers(model)
    n = len(layers)
    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))
    state = {"attn": [False] * n, "mlp": [False] * n}
    for t in ("attn", "mlp"):
        for i in random.sample(range(n), n // 4):
            state[t][i] = True
    load_states(model, layers, state, False)
    cache = PrefixCache(model)
    cache.build([x])
    store, kw = cache.entries[0]
    xc = x.cuda()
    tc = target.cuda()

    rows = []
    with torch.no_grad():
        rows.append(("baseline: model(x).logits (full forward + lm_head + float)", timed(lambda: model(xc).logits, args.reps)[0]))
        rows.append(("cache path: blocks 0..n + norm + lm_head + float", timed(lambda: cache._run(store[0], kw, 0), args.reps)[0]))
        h_last = cache._run(store[0], kw, 0)  # warm
        rows.append(("  of which: norm + lm_head + float", timed(lambda: model.lm_head(model.model.norm(store[n - 1])).float(), args.reps)[0]))
        rows.append(("  one decoder block (avg)", timed(lambda: layers[n // 2](store[n // 2], **kw)[0], args.reps)[0]))
        rows.append(("embedding + mask capture (_layer0_inputs)", timed(lambda: cache._layer0_inputs(xc), args.reps)[0]))
        rows.append(("targets CPU->GPU (pageable)", timed(lambda: target.to("cuda"), args.reps)[0]))
        rows.append(("targets CPU->GPU (pinned)", timed(lambda: target_pinned.to("cuda", non_blocking=True), args.reps)[0]))
        rows.append(("kl_accumulate (incl. empty_cache calls)", timed(lambda: kl_accumulate(h_last, tc, (0, 0)), args.reps)[0]))
        rows.append(("torch.cuda.empty_cache() x1", timed(torch.cuda.empty_cache, args.reps)[0]))

    print(f"seq_len={args.seq_len}, target logits {target.numel() * 2 / 1e9:.2f} GB fp16")
    for name, ms in rows:
        print(f"{ms:9.1f} ms  {name}")


if __name__ == "__main__":
    main()
