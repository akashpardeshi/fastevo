"""Quantization / unstructured sparsity: offline check of first-stage successive-halving rules on --dump_doc_kl data (collected with no cuts).

The dump has, per generation, the three selections in order (stage 1, 2, 3). For each generation we trace
the final-stage winner back to its stage-1 index (survivors are the argsort of full-data fitness), then
replay a halving rule on stage 1: after the first document boundary with >= min_tokens predicted tokens,
keep the `keep` best by running KL. Reported per rule:
  - work: fraction of stage-1 (offspring x token) evaluations still done;
  - winner kept: the generation's eventual winner survives the cut (parent wins count as kept);
  - top16 recall: fraction of the full stage-1 survivors that survive the cut.

usage: python analysis/simulate_compress_stage1_halving.py DUMP.jsonl SURVIVORS_STAGE1 SURVIVORS_STAGE2
"""
import json
import sys

import numpy as np


def fitness(s):
    K = np.array(s["doc_kl"], float)
    w = np.array(s["tokens"], float)
    return K @ w / w.sum(), K, w


def main(path, k1, k2):
    ss = [json.loads(l) for l in open(path)]
    gens = [ss[i:i + 3] for i in range(0, len(ss) - 2, 3)]
    rows = []
    for g in gens:
        f1, K, w = fitness(g[0])
        f2, _, _ = fitness(g[1])
        f3, _, _ = fitness(g[2])
        s1 = np.argsort(f1)[:k1]
        s2 = np.argsort(f2)[:k2]
        win = int(np.argmin(f3))
        winner1 = None if win == g[2]["ref_idx"] else int(s1[s2[win]])
        rows.append((K, w, set(s1.tolist()), winner1))
    print(f"{len(rows)} generations; eventual winner is an offspring in {sum(r[3] is not None for r in rows)}")
    print(f"{'min_tok':>7s} {'keep':>5s} {'work':>6s} {'winner kept':>11s} {'top recall':>10s}")
    for m in (1, 256, 512, 1024):
        for keep in (16, 24, 32, 48, 64):
            if keep >= len(rows[0][0]):
                continue
            works, kept, rec = [], [], []
            for K, w, top, winner in rows:
                n, docs = K.shape
                cum = np.cumsum(w)
                cut = next((d for d in range(docs) if cum[d] >= m), docs - 1)
                run = K[:, : cut + 1] @ w[: cut + 1]
                survive = set(np.argsort(run)[:keep].tolist()) if cut < docs - 1 else set(range(n))
                work = n * cum[cut] + len(survive) * (cum[-1] - cum[cut])
                works.append(work / (n * cum[-1]))
                kept.append(winner is None or winner in survive)
                # final survivors under the rule: best k1 among survivors on all docs
                full = K @ w
                final = set(sorted(survive, key=lambda i: full[i])[: len(top)])
                rec.append(len(final & top) / len(top))
            print(f"{m:7d} {keep:5d} {np.mean(works):6.2f} {np.mean(kept):11.2f} {np.mean(rec):10.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
