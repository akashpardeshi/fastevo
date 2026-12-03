"""Poster figures for FastEvo Route 1 (Mistral-7B-v0.3, depth pruning).

    ../.venv/bin/python analysis/make_poster_figures.py            # -> poster/figures/*.pdf, *.png

Sized for one ~28 cm column of a 61 x 85 cm portrait poster (COL_CM below). Every number is read
from runs/*/Mistral-7B-v0.3/sparsity_*/seed_*/log.jsonl (final record): search_time_s and
full_train_ppl (perplexity on the full 131K-token calibration set, the quantity the search optimizes).
"""

import json
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "poster", "figures")
COL_CM = 28.0
CM = 1 / 2.54

# palette (light): one colour per method, used in every figure
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C_ORIG = MUTED  # original EvoPress (reference, neutral)
C_EXACT = "#1baf7a"  # aqua: exact speedups (fast_eval + prefix cache)
C_EARLY = "#eb6834"  # orange: K=8 + racing + halving, cut at >=256 tokens
C_SAFE = "#2a78d6"  # blue: K=8 + racing + halving, cut at >=1024 tokens (recommended)
C_STEP = "#86b6ef"  # light blue: intermediate approximate step

METHODS = [  # (run group, label, colour, marker)
    ("baseline", "Original EvoPress", C_ORIG, "o"),
    ("exact_fast", "Exact speedups (identical output)", C_EXACT, "s"),
    ("refresh8_race_halve12", "Fast, early halving cut (≥256 tok.)", C_EARLY, "^"),
    ("refresh8_race_halve12_min1024", "Fast, safe halving cut (≥1024 tok.)", C_SAFE, "D"),
]
SPARSITIES = ["0.125", "0.25", "0.375", "0.5"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }
)


def final(group, sp, seed):
    """(search minutes, calibration ppl) of one finished run, or None."""
    p = os.path.join(ROOT, "runs", group, "Mistral-7B-v0.3", f"sparsity_{sp}", f"seed_{seed}", "log.jsonl")
    if not os.path.exists(p):
        return None
    lines = open(p).read().strip().splitlines()
    r = json.loads(lines[-1])
    if r.get("event") != "final" or "full_train_ppl" not in r:
        return None
    return r["search_time_s"] / 60, r["full_train_ppl"]


def runs(group, sp, seeds=(0, 1, 2)):
    return [x for x in (final(group, sp, s) for s in seeds) if x]


def mean(xs):
    return sum(xs) / len(xs)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".{pdf,png}"))


def rounded_barh(ax, y, width, height, color):
    """Horizontal bar, square at the baseline, slightly rounded at the data end."""
    ax.barh(y, width, height=height, color=color, edgecolor="white", linewidth=2)


# ---------------------------------------------------------------- figure 1: method diagram
def fig_method():
    fig = plt.figure(figsize=(COL_CM * CM, 11.5 * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#f6f6f3", ec=AXIS, lw=1.2))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=14, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=11.5, color=INK2, linespacing=1.3)

    def arrow(x0, y0, x1, y1, **kw):
        ax.add_patch(
            FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=INK2, **kw)
        )

    def tag(x, y, w, h, color, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc="white", ec=color, lw=2.4))
        ax.text(x + 1.2, y + h - 1.0, title, ha="left", va="top", fontsize=12, weight="bold", color=INK)
        ax.text(x + 1.2, y + h - 4.4, body, ha="left", va="top", fontsize=10.5, color=INK2, linespacing=1.3)

    # main loop
    by, bh = 15, 12.5
    box(1, by, 17, bh, "Parent", "current best\nconfiguration")
    box(24, by, 19, bh, "Mutate", "32 offspring\n(swap a dropped\nand a kept block)")
    box(49, by, 22, bh, "Stage 1", "score 32 on ~2K tokens\n(KL to dense model)\nkeep best 2")
    box(77, by, 22, bh, "Stage 2", "score 2 + parent\non 32K tokens\nkeep best 1")
    for x0, x1 in ((18.6, 23.4), (43.6, 48.4), (71.6, 76.4)):
        arrow(x0, by + bh / 2, x1, by + bh / 2)
    arrow(88, by + bh + 0.6, 9.5, by + bh + 0.6, connectionstyle="arc3,rad=0.12")
    ax.text(30, 34.6, "next generation (×128 at 25%)", ha="center", va="center", fontsize=11, color=INK2)

    # where each speedup acts
    tag(1, 0.8, 42, 10.6, C_EXACT, "All scoring, Stages 1 and 2 (exact)",
        "prefix cache: each offspring starts at its\nfirst changed block; pinned target logits")
    tag(49, 0.8, 22, 10.6, C_SAFE, "Halving", "score all 32 on ≥1024\ntokens, finish the best 12")
    tag(77, 0.8, 22, 10.6, C_SAFE, "Racing", "stop scoring once\nthe winner is clear")
    for x in (60, 88):
        ax.plot([x, x], [11.8, by - 0.5], color=C_SAFE, lw=2.0, solid_capstyle="round")
    tag(42, 35.6, 57, 7.0, C_SAFE, "Refresh (K = 8)", "reuse each stage's minibatch and cached parent for 8 generations")

    # key
    for i, (c, t) in enumerate([(C_EXACT, "exact: identical results"), (C_SAFE, "approximate: same quality in our runs")]):
        y = 42.0 - i * 3.0
        ax.plot([1.5, 3.5], [y, y], color=c, lw=6, solid_capstyle="butt")
        ax.text(4.5, y, t, va="center", fontsize=10.5, color=INK2)
    save(fig, "fig1_method")


# ---------------------------------------------------------------- figure 2: time breakdown at 25%
def fig_waterfall():
    sp = "0.25"
    steps = [
        ("Original EvoPress", "baseline", C_ORIG),
        ("+ prefix cache, pinned logits\n(exact)", "exact_fast", C_EXACT),
        ("+ refresh K=8, racing", "refresh8_race", C_STEP),
        ("+ halving (≥1024 tokens)", "refresh8_race_halve12_min1024", C_SAFE),
    ]
    vals = [mean([t for t, _ in runs(g, sp)]) for _, g, _ in steps]
    fig, ax = plt.subplots(figsize=(COL_CM * CM, 8.5 * CM))
    ys = list(range(len(steps)))[::-1]
    for y, (label, _, c), v in zip(ys, steps, vals):
        rounded_barh(ax, y, v, 0.62, c)
        note = f"{v:.1f} min" if v == vals[0] else f"{v:.1f} min   {vals[0] / v:.1f}× faster"
        ax.text(v + 0.5, y, note, va="center", fontsize=14, color=INK, weight="bold" if v == vals[-1] else None)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in steps], fontsize=14, color=INK)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Search time on one RTX 5090 (minutes, mean of 3 seeds)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("Search time at 25% depth sparsity", loc="left", pad=10)
    save(fig, "fig2_time_breakdown")
    return dict(zip([s[1] for s in steps], vals))


# ---------------------------------------------------------------- figure 3: speed vs quality, all sparsities
def fig_sparsity():
    fig, axes = plt.subplots(2, 2, figsize=(COL_CM * CM, 20 * CM))
    for ax, sp in zip(axes.flat, SPARSITIES):
        for g, label, c, m in METHODS:
            pts = runs(g, sp)
            if not pts:
                continue
            early = g == "refresh8_race_halve12"  # drawn smaller and on top: often the same model as the safe cut
            ax.scatter([t for t, _ in pts], [p for _, p in pts], s=55 if early else 110, color=c, marker=m,
                       edgecolors="white", linewidths=1.4, zorder=4 if early else 3, label=label)
        ax.set_title(f"{float(sp) * 100:g}% depth sparsity", loc="left", fontsize=15)
        ax.set_xlim(0, 40)
        ax.margins(y=0.25)
        if sp == "0.5":
            early = runs("refresh8_race_halve12", sp)
            bad = max(early, key=lambda x: x[1])
            ax.annotate("early cut stalls\n(fixed by ≥1024)", xy=bad, xytext=(bad[0] + 9, bad[1] - 3),
                        fontsize=12, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    for ax in axes[1]:
        ax.set_xlabel("Search time (minutes)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Calibration perplexity")
    handles, labels = axes.flat[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07),
               handletextpad=0.3, columnspacing=1.2)
    fig.text(0.5, -0.015, "One point per seed (3 seeds; original EvoPress: 3 seeds at 25%, 1 elsewhere). "
             "Lower and further left is better.", ha="center", fontsize=11.5, color=INK2)
    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    save(fig, "fig3_sparsity")


# ---------------------------------------------------------------- figure 4: 50% ablation
def fig_ablation():
    sp = "0.5"
    rows = [
        ("Exact speedups only", "exact_fast", C_EXACT),
        ("+ halving only", "halve12", MUTED),
        ("+ racing only", "race_z2.5_m4", MUTED),
        ("+ refresh K=8 only", "refresh8", MUTED),
        ("+ refresh K=8, racing", "refresh8_race", MUTED),
        ("+ refresh, racing, halving ≥256", "refresh8_race_halve12", C_EARLY),
        ("+ refresh, racing, halving ≥1024", "refresh8_race_halve12_min1024", C_SAFE),
    ]
    fig, ax = plt.subplots(figsize=(COL_CM * CM, 10.5 * CM))
    ys = list(range(len(rows)))[::-1]
    ref = mean([p for _, p in runs("exact_fast", sp, (0, 1))])
    ax.axvline(ref, color=AXIS, lw=1.5, zorder=1)
    ax.text(ref, ys[0] + 0.62, "exact (mean)", fontsize=12, color=INK2, ha="center", va="bottom")
    tr = ax.get_yaxis_transform()
    ax.text(1.03, ys[0] + 0.62, "search time", transform=tr, fontsize=12, color=INK2, ha="left", va="bottom")
    for y, (label, g, c) in zip(ys, rows):
        pts = runs(g, sp, (0, 1))  # the ablation used seeds 0 and 1
        ps = [p for _, p in pts]
        ax.plot([min(ps), max(ps)], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(ps, [y] * len(ps), s=110, color=c, edgecolors="white", linewidths=1.6, zorder=3)
        ax.text(1.03, y, f"{mean([t for t, _ in pts]):.1f} min", transform=tr, va="center", fontsize=13, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13.5, color=INK)
    ax.set_xlim(38, 58)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("Calibration perplexity (one dot per seed, seeds 0 and 1; lower is better)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("50% depth sparsity: which component costs quality?", loc="left", pad=24)
    save(fig, "fig4_ablation_50")


# ---------------------------------------------------------------- figure 5: equal compute vs. EvoPress
def record(group, sp, seed):
    p = os.path.join(ROOT, "runs", group, "Mistral-7B-v0.3", f"sparsity_{sp}", f"seed_{seed}", "log.jsonl")
    if not os.path.exists(p):
        return None
    r = json.loads(open(p).read().strip().splitlines()[-1])
    return r if r.get("event") == "final" and "full_train_ppl" in r else None


def equal_time_groups(sp, metric):
    """{label: (list of metric values, mean minutes)}. Best-of-3 picks the lowest calibration ppl among
    seeds {0,1,2}, {3,4,5}, {6,7,8} and reports that run's metric (selection never sees test data)."""
    def collect(group, seeds):
        rs = [r for r in (record(group, sp, s) for s in seeds) if r]
        return [r[metric] for r in rs], [r["search_time_s"] / 60 for r in rs]

    out = {}
    v, t = collect("exact_fast", (0, 1, 2))  # same models as original EvoPress; time from the original code
    orig_t = [x / 60 for x in [record("baseline", sp, 0)["search_time_s"]]] if record("baseline", sp, 0) else t
    out["EvoPress\n(1 run)"] = (v, mean(orig_t))
    v, t = collect("refresh8_race_halve12_min1024", (0, 1, 2))
    out["FastEvo\n(1 run)"] = (v, mean(t))
    best, bt = [], []
    for trio in ((0, 1, 2), (3, 4, 5), (6, 7, 8)):
        rs = [r for r in (record("refresh8_race_halve12_min1024", sp, s) for s in trio) if r]
        if len(rs) == 3:
            b = min(rs, key=lambda r: r["full_train_ppl"])
            best.append(b[metric])
            bt.append(sum(r["search_time_s"] for r in rs) / 60)
    if best:
        out["FastEvo\nbest of 3"] = (best, mean(bt))
    v, t = collect("fast_equal_time", (0, 1, 2))
    if v:
        out["FastEvo\n3× gens"] = (v, mean(t))
    return out


def fig_equal_time(metric="ppl_eval/fineweb_edu", metric_label="FineWeb-Edu test perplexity"):
    sps = ["0.375", "0.5"]
    colors = [C_ORIG, C_SAFE, C_SAFE, C_SAFE]
    fig, axes = plt.subplots(1, 2, figsize=(COL_CM * CM, 10 * CM))
    for ax, sp in zip(axes, sps):
        groups = equal_time_groups(sp, metric)
        for i, ((label, (vals, mins)), c) in enumerate(zip(groups.items(), colors)):
            ax.scatter([i] * len(vals), vals, s=90, color=c, edgecolors="white", linewidths=1.5, zorder=3,
                       marker="o" if i == 0 else "D")
            if vals:
                m = mean(vals)
                ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=2, zorder=4, solid_capstyle="butt")
            ax.text(i, -0.2, f"{mins:.0f} min", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=11.5, color=INK2)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(list(groups), fontsize=11.5)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.margins(y=0.2)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{float(sp) * 100:g}% depth sparsity", loc="left", fontsize=15)
    axes[0].set_ylabel(metric_label)
    fig.text(0.5, -0.06, "Dots: independent runs; bar: mean. Best-of-3 picks by calibration perplexity, "
             "never by test data.", ha="center", fontsize=11, color=INK2)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5_equal_time")


def drop_config(group, sp, seed):
    """Final config as 64 bits (attn, mlp per block), or None if the run is missing."""
    p = os.path.join(ROOT, "runs", group, "Mistral-7B-v0.3", f"sparsity_{sp}", f"seed_{seed}",
                     "layer_drop_config.txt")
    if not os.path.exists(p):
        return None
    bits = []
    for tok in open(p).read().split():
        bits += [int("attn" in tok), int("mlp" in tok)]
    return bits


def local_optima_pairs(sp):
    """Hamming distances between final configs, grouped by how the two runs are related."""
    def ham(a, b):
        return sum(x != y for x, y in zip(a, b))

    def seeds(group, rng):
        return {s: c for s in rng if (c := drop_config(group, sp, s)) is not None}

    exact = seeds("exact_fast", range(3))
    fast = seeds("refresh8_race_halve12_min1024", range(9))
    long = seeds("fast_equal_time", range(3))
    rows = {
        "EvoPress,\ndifferent seeds": [ham(exact[a], exact[b]) for a, b in itertools.combinations(exact, 2)],
        "FastEvo,\ndifferent seeds": [ham(fast[a], fast[b]) for a, b in itertools.combinations(fast, 2)],
        "FastEvo, same run\ncontinued 3× longer": [ham(fast[s], long[s]) for s in long if s in fast],
    }
    return rows


def fig_local_optima():
    sps = ["0.375", "0.5"]
    colors = [C_ORIG, C_SAFE, C_SAFE]
    markers = ["o", "D", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_CM * CM, 8.5 * CM), sharey=True)
    for ax, sp in zip(axes, sps):
        rows = local_optima_pairs(sp)
        for r, ((label, ds), c, mk) in enumerate(zip(rows.items(), colors, markers)):
            y = len(rows) - 1 - r
            seen = {}
            for d in sorted(ds):  # stack repeated distances so every pair stays visible
                k = seen.get(d, 0)
                seen[d] = k + 1
                off = (k + 1) // 2 * 0.15 * (1 if k % 2 else -1)
                ax.scatter(d, y + off, s=48, color=c, marker=mk, edgecolors="white", linewidths=1.2, zorder=3)
            if ds:
                med = sorted(ds)[len(ds) // 2]
                ax.plot([med, med], [y - 0.42, y + 0.42], color=INK, lw=2, zorder=2, solid_capstyle="butt")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(list(rows)[::-1], fontsize=11.5)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, 24)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Blocks that differ (of 64 attn/MLP)")
        ax.set_title(f"{float(sp) * 100:g}% depth sparsity", loc="left", fontsize=15)
    fig.text(0.5, -0.05, "Each dot compares the final configurations of two runs; bar: median. "
             "Searching longer stays put; restarting lands somewhere new.",
             ha="center", fontsize=11, color=INK2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig6_local_optima")


if __name__ == "__main__":
    fig_local_optima()
    fig_method()
    print(fig_waterfall())
    fig_sparsity()
    fig_ablation()
    fig_equal_time()
