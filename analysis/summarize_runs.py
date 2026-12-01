"""Summarize final quality and search time per run group across seeds.

    python analysis/summarize_runs.py runs/exact_fast runs/race_z2.5_m4 [--sparsity 0.25]

For each group: per-seed search time and final test perplexities (from the 'final' JSONL record),
then mean +- std over seeds, and paired speedups of every group vs. the first one (same seed).
"""

import argparse
import glob
import json
import os

import numpy as np

DATASETS = ["wikitext2", "c4", "fineweb_edu"]


def load_final(path):
    recs = [json.loads(l) for l in open(path)]
    final = [r for r in recs if r["event"] == "final"]
    return final[0] if final else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+")
    p.add_argument("--model", default="Mistral-7B-v0.3")
    p.add_argument("--sparsity", default="0.25")
    args = p.parse_args()

    table = {}
    for g in args.groups:
        runs = {}
        for path in sorted(glob.glob(os.path.join(g, args.model, f"sparsity_{args.sparsity}", "seed_*", "log.jsonl"))):
            f = load_final(path)
            if f is not None:
                runs[os.path.basename(os.path.dirname(path))] = f
        table[g] = runs

    name = lambda g: os.path.basename(g.rstrip("/"))
    print(f"{'group':18s} {'seed':7s} {'search min':>10s} " + " ".join(f"{d:>11s}" for d in DATASETS) + "  config")
    for g, runs in table.items():
        for seed, f in runs.items():
            ppl = " ".join(f"{f.get('ppl_eval/' + d, float('nan')):11.2f}" for d in DATASETS)
            cfg = "".join({"none": ".", "attn": "a", "mlp": "m", "attn+mlp": "X"}[c] for c in f["parent"])
            print(f"{name(g):18s} {seed:7s} {f['search_time_s'] / 60:10.1f} {ppl}  {cfg}")
    print()
    ref = args.groups[0]
    print(f"{'group':18s} {'n':>2s} {'search min':>14s} " + " ".join(f"{d:>15s}" for d in DATASETS) + f"  speedup vs {name(ref)}")
    for g, runs in table.items():
        if not runs:
            continue
        t = np.array([f["search_time_s"] / 60 for f in runs.values()])
        cols = []
        for d in DATASETS:
            v = np.array([f.get("ppl_eval/" + d, np.nan) for f in runs.values()])
            cols.append(f"{v.mean():7.2f} ± {v.std():5.2f}")
        paired = [table[ref][s]["search_time_s"] / f["search_time_s"] for s, f in runs.items() if s in table[ref]]
        sp = f"{np.mean(paired):.2f}x (n={len(paired)})" if paired else "-"
        print(f"{name(g):18s} {len(runs):2d} {t.mean():7.1f} ± {t.std():4.1f} " + " ".join(cols) + f"  {sp}")
    print("\nconfig legend: . kept, a attention dropped, m MLP dropped, X both dropped (block 0 first)")


if __name__ == "__main__":
    main()
