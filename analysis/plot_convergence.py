"""Plot EvoPress search convergence from log.jsonl files (one per seed).

Two panels sharing the x-axis (search wall-clock, eval excluded):
  left  - test perplexity of the current parent (WikiText-2, C4, FineWeb-Edu)
  right - train KL of the current parent (the search's own, noisy fitness)
Seeds are drawn as a median line with a min-max band.

Usage:
  python analysis/plot_convergence.py runs/baseline/Mistral-7B-v0.3/sparsity_0.25 \
      --out analysis/figs/mistral_0.25.png [--paper wikitext2=8.66 c4=12.04 fineweb_edu=9.92]
"""

import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

# Reference palette, categorical slots 1-3 (validated all-pairs for 3 series)
COLORS = {"wikitext2": "#2a78d6", "c4": "#eb6834", "fineweb_edu": "#1baf7a"}
LABELS = {"wikitext2": "WikiText-2", "c4": "C4", "fineweb_edu": "FineWeb-Edu"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def load_runs(run_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(run_dir, "seed_*", "log.jsonl"))):
        recs = [json.loads(l) for l in open(path)]
        gens = [r for r in recs if r["event"] in ("generation", "final")]
        runs.append({"seed": os.path.basename(os.path.dirname(path)), "gens": gens})
    return runs


def series(gens, key):
    pts = [(g["search_time_s"] / 60, g[key]) for g in gens if key in g]
    return np.array(pts) if pts else np.empty((0, 2))


def band(ax, runs, key, color, label):
    curves = [series(r["gens"], key) for r in runs]
    curves = [c for c in curves if len(c)]
    if not curves:
        return
    n = min(len(c) for c in curves)
    t = np.mean([c[:n, 0] for c in curves], axis=0)
    y = np.array([c[:n, 1] for c in curves])
    if len(curves) > 1:
        ax.fill_between(t, y.min(0), y.max(0), color=color, alpha=0.15, linewidth=0)
    ax.plot(t, np.median(y, 0), color=color, linewidth=2, label=label)
    ax.annotate(f"{np.median(y[:, -1]):.2f}", (t[-1], np.median(y[:, -1])), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK_2)


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Search time (min, eval excluded)", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--paper", nargs="*", default=[], help="dataset=value reference lines")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    runs = load_runs(args.run_dir)
    assert runs, f"no seed_*/log.jsonl under {args.run_dir}"
    paper = dict(kv.split("=") for kv in args.paper)

    fig, (ax_ppl, ax_kl) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ds, color in COLORS.items():
        band(ax_ppl, runs, f"ppl_eval/{ds}", color, LABELS[ds])
        if ds in paper:
            ax_ppl.axhline(float(paper[ds]), color=color, linewidth=1, linestyle=(0, (4, 3)), alpha=0.8)
    ax_ppl.set_yscale("log")
    ax_ppl.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    ax_ppl.yaxis.set_minor_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    style(ax_ppl, "Test perplexity of current parent", "Perplexity (log)")
    handles, labels = ax_ppl.get_legend_handles_labels()
    if paper:
        handles.append(plt.Line2D([], [], color=INK_2, linewidth=1, linestyle=(0, (4, 3))))
        labels.append("Paper (Table 12)")
    ax_ppl.legend(handles, labels, frameon=False, fontsize=9)

    band(ax_kl, runs, "train_fitness", "#2a78d6", "Train KL")
    style(ax_kl, "Search fitness (KL on random calibration minibatch)", "KL divergence")

    fig.suptitle(args.title or f"{args.run_dir}  ({len(runs)} seed{'s' if len(runs) > 1 else ''})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
