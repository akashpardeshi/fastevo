"""Offline simulation of racing selection on logged stage-2 evaluations.

Input: selection_details.jsonl written by evo_drop_search.py --log_selection_details (exact run).

Stage 2 scores the parent and the stage-1 survivors on the same ~32K tokens, which arrive as
~30 documents. Racing processes documents in the logged order and, after each one, drops an offspring
whose running paired difference d = KL(offspring) - KL(parent) (token-weighted) is more than z
standard errors above 0, once at least `min_docs` documents are seen. When every offspring is dropped
the parent is declared the winner and its evaluation stops too.

Reported per (z, min_docs):
  work saved   - fraction of stage-2 (tokens x executed blocks) avoided
  flips        - generations where racing picks a different survivor than the full evaluation
  regret       - mean full-minibatch KL excess of the racing pick over the true pick (all generations)

    python analysis/simulate_racing.py runs/details/Mistral-7B-v0.3/sparsity_0.25/seed_0/selection_details.jsonl
"""

import argparse
import json
import math

import numpy as np

NUM_BLOCKS = 32


def per_doc(chunks):
    """List of (mean KL, tokens) per document from per-chunk (mean, tokens)."""
    out = []
    for doc in chunks:
        tok = sum(n for _, n in doc)
        out.append((sum(v * n for v, n in doc) / tok, tok))
    return out


def weighted_mean_se(diffs, weights):
    w = np.asarray(weights, float)
    x = np.asarray(diffs, float)
    m = np.sum(w * x) / np.sum(w)
    if len(x) < 2:
        return m, math.inf
    # standard error of a weighted mean (effective sample size)
    var = np.sum(w * (x - m) ** 2) / np.sum(w)
    n_eff = np.sum(w) ** 2 / np.sum(w**2)
    return m, math.sqrt(var / max(n_eff - 1, 1))


def simulate(gen_rec, z, min_docs):
    ref = gen_rec["ref_idx"]
    cands = gen_rec["candidates"]
    fit = gen_rec["fitness"]
    docs = {i: per_doc(c["chunks"]) for i, c in enumerate(cands)}
    blocks = {i: NUM_BLOCKS - (c["start"] or 0) for i, c in enumerate(cands)}
    n_docs = len(docs[ref])
    offspring = [i for i in range(len(cands)) if i != ref]

    full_work = sum(tok * blocks[i] for i in docs for _, tok in docs[i])
    active = set(offspring)
    work = 0.0
    seen = 0
    for d in range(n_docs):
        if not active:
            break
        seen = d + 1
        work += docs[ref][d][1] * blocks[ref]
        for i in list(active):
            work += docs[i][d][1] * blocks[i]
        for i in list(active):
            diffs = [docs[i][k][0] - docs[ref][k][0] for k in range(seen)]
            weights = [docs[ref][k][1] for k in range(seen)]
            m, se = weighted_mean_se(diffs, weights)
            if seen >= min_docs and m > z * se:
                active.discard(i)

    # winner among parent + surviving offspring, by their KL on the documents actually seen
    def partial_kl(i):
        tok = sum(t for _, t in docs[i][:seen])
        return sum(v * t for v, t in docs[i][:seen]) / tok

    finalists = [ref] + sorted(active)
    if seen < n_docs and not active:
        pick = ref
    else:
        pick = min(finalists, key=partial_kl)
    true_pick = gen_rec["survivors"][0]
    return {
        "work": work,
        "full_work": full_work,
        "flip": pick != true_pick,
        "regret": fit[pick] - fit[true_pick],
        "docs_seen": seen,
        "n_docs": n_docs,
        "true_is_parent": true_pick == ref,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("details")
    p.add_argument("--z", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    p.add_argument("--min_docs", type=int, nargs="+", default=[2, 4, 8])
    args = p.parse_args()

    recs = [json.loads(l) for l in open(args.details)]
    stage2 = [r for r in recs if r["stage"] == "stage2" and r["ref_idx"] is not None]
    stage1 = [r for r in recs if r["stage"] == "stage1"]
    n_docs = [len(r["candidates"][0]["chunks"]) for r in stage2]
    parent_wins = sum(r["survivors"][0] == r["ref_idx"] for r in stage2)
    print(f"{len(stage2)} stage-2 selections, {np.mean(n_docs):.1f} docs each (min {min(n_docs)}, max {max(n_docs)})")
    print(f"parent kept in {parent_wins}/{len(stage2)} generations")

    # Paired noise: per-document diff spread vs. the full-minibatch fitness gap
    gaps, doc_sd = [], []
    for r in stage2:
        ref = r["ref_idx"]
        dref = per_doc(r["candidates"][ref]["chunks"])
        for i, c in enumerate(r["candidates"]):
            if i == ref:
                continue
            d = per_doc(c["chunks"])
            diffs = [a[0] - b[0] for a, b in zip(d, dref)]
            gaps.append(r["fitness"][i] - r["fitness"][ref])
            doc_sd.append(np.std(diffs))
    gaps = np.array(gaps)
    print(
        f"offspring - parent full-minibatch KL gap: median {np.median(gaps):+.4f}, "
        f"|gap| < 0.01 in {np.mean(np.abs(gaps) < 0.01):.0%}; per-document diff sd median {np.median(doc_sd):.4f}"
    )
    # Fitness spread across generations for the same parent (unpaired noise in the log's train_fitness)
    print()
    print(f"{'z':>5s} {'min_docs':>8s} {'work saved':>10s} {'flips':>7s} {'flip→worse':>10s} {'mean regret':>12s} {'max regret':>11s}")
    for min_docs in args.min_docs:
        for z in args.z:
            res = [simulate(r, z, min_docs) for r in stage2]
            saved = 1 - sum(x["work"] for x in res) / sum(x["full_work"] for x in res)
            flips = sum(x["flip"] for x in res)
            worse = sum(x["flip"] and x["regret"] > 0 for x in res)
            reg = [x["regret"] for x in res]
            print(f"{z:5.1f} {min_docs:8d} {saved:10.1%} {flips:4d}/{len(res):<3d} {worse:10d} {np.mean(reg):12.5f} {max(reg):11.5f}")
    print("\nregret = KL(racing pick) - KL(full-eval pick) on the full stage-2 minibatch (0 when no flip).")
    print(f"(stage 1: {len(stage1)} selections logged; parent not scored there, so racing vs parent is not simulated)")


if __name__ == "__main__":
    main()
