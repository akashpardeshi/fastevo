"""Offline check: can a cheap surrogate decide which stage-1 offspring are worth scoring?

    python analysis/simulate_surrogate.py runs/details_cfg/Mistral-7B-v0.3/sparsity_0.25/seed_0/selection_details.jsonl

Replays a logged exact run. In each generation after `warmup`, a ridge model on the dropped-unit
indicators predicts each offspring's stage-1 KL; only the `m` best-predicted offspring (plus `r`
random others, to keep the model honest) are scored, and stage 1 keeps the best 2 of those by their
real KL. The model is trained online, only on offspring it actually scored in earlier generations
(per-generation centering absorbs the minibatch changing each generation).

Reported per setting:
  same      generations where the 2 stage-1 survivors equal the exact run's
  lost      generations where the exact run's parent changed but its winning offspring would not
            have survived stage 1 (an improvement the trajectory would miss)
  first     first generation whose survivors differ (the trajectory is identical before it)
  work      stage-1 tokens x executed blocks, relative to scoring all offspring
  rho       mean Spearman correlation of predicted vs. real KL over all offspring (diagnostic)
"""

import argparse
import json
import random

import numpy as np

NUM_LAYERS = 32


def featurize(cfg, kind):
    a = np.array([c == "1" for c in cfg["attn"]], float)
    m = np.array([c == "1" for c in cfg["mlp"]], float)
    feats = [a, m]
    if kind in ("pair", "pair+adj"):
        feats.append(a * m)  # whole block dropped
    if kind == "pair+adj":
        both = np.maximum(a, m)
        feats.append(both[:-1] * both[1:])  # something dropped in two consecutive blocks
    return np.concatenate(feats)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def load(path):
    recs = [json.loads(l) for l in open(path)]
    gens = {}
    for r in recs:
        gens.setdefault(r["gen"], {})[r["stage"]] = r
    return [gens[g] for g in sorted(gens)]


def simulate(gens, m, r, warmup, lam, kind, seed=0):
    rng = random.Random(seed)
    X_rows, y_rows = [], []
    same = lost = 0
    first = None
    work_full = work_sim = 0.0
    rhos = []
    for gi, g in enumerate(gens):
        s1, s2 = g["stage1"], g["stage2"]
        X = np.stack([featurize(c, kind) for c in s1["configs"]])
        y = np.array(s1["fitness"])
        blocks = np.array([NUM_LAYERS - c["start"] for c in s1["candidates"]], float)
        n = len(y)
        if gi < warmup or not X_rows:
            evaluated = list(range(n))
        else:
            Xt, yt = np.concatenate(X_rows), np.concatenate(y_rows)
            w = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ yt)
            pred = X @ w
            rhos.append(spearman(pred, y))
            order = list(np.argsort(pred))
            evaluated = order[: m - r]
            rest = order[m - r :]
            evaluated += rng.sample(rest, min(r, len(rest)))
        ev = np.array(evaluated)
        # online training data: only what was scored, centered within this generation
        Xe, ye = X[ev], y[ev]
        X_rows.append(Xe - Xe.mean(0))
        y_rows.append(ye - ye.mean())
        work_full += blocks.sum()
        work_sim += blocks[ev].sum()

        k = len(s1["survivors"])
        true_surv = set(s1["survivors"])
        sim_surv = set(ev[np.argsort(y[ev])[:k]].tolist())
        if sim_surv == true_surv:
            same += 1
        elif first is None:
            first = s1["gen"]
        # did the exact run accept an offspring this generation, and would we have kept it?
        win = s2["survivors"][0]
        if win != s2["ref_idx"]:
            win_cfg = s2["configs"][win]
            idx = s1["configs"].index(win_cfg)
            lost += idx not in sim_surv
    return dict(same=same, lost=lost, first=first, work=work_sim / work_full, rho=float(np.mean(rhos)) if rhos else float("nan"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("details")
    p.add_argument("--m", type=int, nargs="+", default=[4, 6, 8, 12, 16])
    p.add_argument("--r", type=int, nargs="+", default=[0, 2])
    p.add_argument("--warmup", type=int, nargs="+", default=[5])
    p.add_argument("--lam", type=float, nargs="+", default=[1.0])
    p.add_argument("--features", nargs="+", default=["linear", "pair", "pair+adj"])
    args = p.parse_args()
    gens = load(args.details)
    accepted = sum(g["stage2"]["survivors"][0] != g["stage2"]["ref_idx"] for g in gens)
    print(f"{len(gens)} generations, parent replaced in {accepted}")
    print(f"{'features':9s} {'warm':>4s} {'lam':>5s} {'m':>3s} {'r':>2s} {'same':>8s} {'lost':>5s} {'first':>6s} {'work':>6s} {'rho':>6s}")
    for kind in args.features:
        for warm in args.warmup:
            for lam in args.lam:
                for m in args.m:
                    for r in args.r:
                        if r >= m:
                            continue
                        s = simulate(gens, m, r, warm, lam, kind)
                        print(
                            f"{kind:9s} {warm:4d} {lam:5.1f} {m:3d} {r:2d} {s['same']:4d}/{len(gens):<3d} {s['lost']:5d} "
                            f"{str(s['first']):>6s} {s['work']:6.0%} {s['rho']:6.2f}"
                        )


if __name__ == "__main__":
    main()
