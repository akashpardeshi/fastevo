"""Compare search runs that should follow the same trajectory (same seed), against a reference run.

    python analysis/compare_runs.py runs/check_baseline runs/check_prefix ... [--sparsity 0.25 --seed 0]

Checks the trajectories are identical (parent + bitwise fitness at every generation) and prints
search time, per-stage time, block-token work and speedups relative to the first run given.
"""

import argparse
import json
import os


def load(group, model, sparsity, seed):
    path = os.path.join(group, model, f"sparsity_{sparsity}", f"seed_{seed}", "log.jsonl")
    recs = [json.loads(l) for l in open(path)]
    setup = next(r for r in recs if r["event"] == "setup")
    gens = [r for r in recs if r["event"] == "generation"]
    return setup, gens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+")
    p.add_argument("--model", default="Mistral-7B-v0.3")
    p.add_argument("--sparsity", default="0.25")
    p.add_argument("--seed", default="0")
    args = p.parse_args()

    runs = [(g, *load(g, args.model, args.sparsity, args.seed)) for g in args.groups]
    n = min(len(gens) for _, _, gens in runs)
    ref_name, _, ref = runs[0]
    print(f"{n} generations compared, reference = {ref_name}\n")
    header = f"{'run':28s} {'same traj':>9s} {'search s':>9s} {'speedup':>8s} {'stage1 s':>9s} {'stage2 s':>9s} {'work x':>7s} {'peak GB':>8s}"
    print(header)
    print("-" * len(header))
    R = ref[n - 1]

    def work(g):  # older logs predate block_token_forwards: every candidate ran all blocks
        return g.get("block_token_forwards", g["tokens_forwarded"] * 32)

    for name, setup, gens in runs:
        same = all(a["parent"] == b["parent"] and a["train_fitness"] == b["train_fitness"] for a, b in zip(ref[:n], gens[:n]))
        G = gens[n - 1]
        print(
            f"{os.path.basename(name.rstrip('/')):28s} {str(same):>9s} {G['search_time_s']:9.1f} "
            f"{R['search_time_s'] / G['search_time_s']:7.2f}x {G.get('stage1_time_s', float('nan')):9.1f} "
            f"{G.get('stage2_time_s', float('nan')):9.1f} {work(R) / work(G):6.2f}x "
            f"{G.get('peak_gpu_mem_gb', float('nan')):8.1f}"
        )
    print("\nwork x = reduction in (tokens x decoder blocks executed) vs reference; search time excludes test-set eval.")


if __name__ == "__main__":
    main()
