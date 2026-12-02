"""Offline check: can stage 1 stop scoring obvious losers early (successive halving)?

    python analysis/simulate_stage1_halving.py runs/details/Mistral-7B-v0.3/sparsity_0.25/seed_0/selection_details.jsonl

Stage 1 scores 32 offspring on ~2048 tokens (3-6 documents) and keeps the best 2. Here every
offspring is scored on the first document, only the `keep` best (by KL on that document) continue
to the remaining documents, and the final pick is the best 2 by full KL among those. The trajectory
is unchanged in every generation where this picks the same 2 survivors as the full evaluation.
Work is counted as tokens x executed blocks, using each candidate's prefix-cache start block.
"""

import argparse
import json

import numpy as np

NUM_LAYERS = 32


def doc_kls(cand):
    """Per-document (mean KL, predicted tokens) from the logged per-chunk KLs."""
    out = []
    for chunks in cand["chunks"]:
        tok = sum(n for _, n in chunks)
        out.append((sum(k * n for k, n in chunks) / max(tok, 1), tok))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("details")
    p.add_argument("--keep", type=int, nargs="+", default=[4, 6, 8, 12, 16])
    p.add_argument("--min_tokens", type=int, nargs="+", default=[0], help="cut once this many predicted tokens are scored (0 = after the first document)")
    args = p.parse_args()
    recs = [json.loads(l) for l in open(args.details)]
    stage1 = [r for r in recs if r["stage"] == "stage1"]
    print(f"{len(stage1)} stage-1 selections")
    gens = {}
    for r in recs:
        gens.setdefault(r["gen"], {})[r["stage"]] = r
    has_cfg = "configs" in stage1[0]
    print(f"{'min_tok':>7s} {'keep':>4s} {'same survivors':>15s} {'lost':>6s} {'first diff gen':>15s} {'stage-1 work':>13s}")
    for min_tok, keep in [(m, k) for m in args.min_tokens for k in args.keep]:
        lost = 0
        same, first, work_full, work_sim = 0, None, 0.0, 0.0
        for r in stage1:
            cands = r["candidates"]
            docs = [doc_kls(c) for c in cands]
            blocks = [NUM_LAYERS - c["start"] for c in cands]
            full = [sum(k * t for k, t in d) / sum(t for _, t in d) for d in docs]
            true_surv = set(np.argsort(full)[: len(r["survivors"])].tolist())
            assert true_surv == set(r["survivors"]), "logged survivors should be the full-KL top-k"
            cum, n_docs = 0, 0  # documents scored before the cut
            while n_docs < len(docs[0]) and (n_docs == 0 or cum < min_tok):
                cum += docs[0][n_docs][1]
                n_docs += 1
            part = [sum(k * t for k, t in d[:n_docs]) / max(sum(t for _, t in d[:n_docs]), 1) for d in docs]
            kept = np.argsort(part)[:keep]
            sim_surv = set(sorted(kept, key=lambda i: full[i])[: len(r["survivors"])])
            for i, d in enumerate(docs):
                tot = sum(t for _, t in d)
                work_full += tot * blocks[i]
                work_sim += (tot if i in kept else sum(t for _, t in d[:n_docs])) * blocks[i]
            if sim_surv == true_surv:
                same += 1
            elif first is None:
                first = r["gen"]
            s2 = gens[r["gen"]].get("stage2")
            if has_cfg and s2 and s2["survivors"][0] != s2["ref_idx"]:
                lost += r["configs"].index(s2["configs"][s2["survivors"][0]]) not in sim_surv
        lost_s = str(lost) if has_cfg else "-"
        print(f"{min_tok:7d} {keep:4d} {same:7d}/{len(stage1):<7d} {lost_s:>6s} {str(first):>15s} {work_sim / work_full:12.0%}")


if __name__ == "__main__":
    main()
