"""Offline check of racing rules on per-document KL dumps (--dump_doc_kl, collected with racing off).

Each dump line is one selection: every candidate's KL on every document of the stage minibatch. For a
rule we replay the documents in order, drop candidates as the rule says, and compare with the full
selection (top-`keep` by token-weighted KL on all documents):
  - work: fraction of (candidate, document-token) evaluations still done (parent's are free: cached);
  - agree: survivors identical to the full selection;
  - best kept: the full selection's best candidate survives (what matters before the final stage);
  - regret: full-data KL of the chosen best minus the true best, relative to the true best.

usage: python analysis/simulate_leader_racing.py DUMP.jsonl [DUMP2.jsonl ...]
"""

import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src.fast_search import pairwise_worse  # noqa: E402
from src.racing import clearly_worse  # noqa: E402


def replay(K, w, keep, ref, rule, z, min_docs):
    n, docs = K.shape
    active = set(range(n))
    work = 0.0
    seen = docs
    for d in range(docs):
        if not (active - {ref}) or (rule == "leader" and len(active) <= keep and d > 0):
            seen = d
            break
        work += w[d] * len(active - {ref})
        ww = w[: d + 1]
        if d + 1 < min_docs:
            continue
        if rule == "parent" and ref is not None:
            for i in list(active - {ref}):
                if clearly_worse(list(K[i, : d + 1]), list(K[ref, : d + 1]), list(ww), z, min_docs):
                    active.discard(i)
        elif rule == "leader" and len(active) > keep:
            ids = sorted(active)
            worse = pairwise_worse(K[ids, : d + 1], ww, z)
            out = {i for i, b in zip(ids, worse.sum(1)) if b < keep}
            if len(out) >= keep:
                active = out
    means = {i: (K[i, :seen] @ w[:seen]) / w[:seen].sum() for i in active}
    chosen = sorted(active, key=means.get)[:keep]
    return chosen, work


def main(paths):
    sels = [json.loads(l) for p in paths for l in open(p)]
    by_keep = {}
    for s in sels:
        by_keep.setdefault(s["keep"], []).append(s)
    rules = [("leader", z, m) for z in (1.0, 1.5, 2.0, 2.5, 3.0) for m in (2, 4)] + [("parent", 2.5, 4)]
    for keep, ss in sorted(by_keep.items()):
        print(f"\n== stages with keep={keep}: {len(ss)} selections, {ss[0]['n']} candidates, "
              f"{len(ss[0]['tokens'])} docs")
        print(f"{'rule':8s} {'z':>4s} {'min':>3s} {'work':>6s} {'agree':>6s} {'mean regret':>12s} {'max regret':>11s} {'best kept':>9s}")
        for rule, z, m in rules:
            works, agrees, regrets, kept = [], [], [], []
            for s in ss:
                K = np.array(s["doc_kl"], float)
                w = np.array(s["tokens"], float)
                ref = s["ref_idx"]
                full = K @ w / w.sum()
                best = np.argsort(full)[:keep]
                chosen, work = replay(K, w, keep, ref, rule, z, m)
                total = w.sum() * (len(K) - (ref is not None))
                works.append(work / total)
                agrees.append(set(chosen) == set(best))
                kept.append(best[0] in chosen)
                regrets.append((full[chosen].min() - full[best].min()) / full[best].min())
            print(f"{rule:8s} {z:4.1f} {m:3d} {np.mean(works):6.2f} {np.mean(agrees):6.2f} "
                  f"{np.mean(regrets):12.2e} {np.max(regrets):11.2e} {np.mean(kept):9.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
