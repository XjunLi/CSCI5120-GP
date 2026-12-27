"""Reproduce the two main figures and two supplementary plots for the text track."""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter

INK, BLUE, RED, GRAY = "#20232a", "#185486", "#b24920", "#687686"
SEEDS = (42, 43, 44)
VOCABS = (2048, 3072, 4096, 6144, 8192)
CONTEXTS = (256, 512, 1024, 2048)
ROUNDS = range(7)
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .6,
    "axes.titlepad": 7, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
    "grid.color": "#d9dee4", "grid.linewidth": .45,
    "legend.frameon": False, "legend.fontsize": 9, "legend.handletextpad": .5,
    "savefig.dpi": 320, "savefig.facecolor": "white", "pdf.fonttype": 42,
}


def read(path, keys):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] if k in ("arm", "factor") else int(row[k]) for k in keys)
            if key in rows:
                raise ValueError(f"Duplicate key in {path}: {key}")
            rows[key] = row
    return rows


def number(row, field):
    x = float(row[field])
    if not isfinite(x):
        raise ValueError(f"Invalid {field}: {x}")
    return x


def grid_data(path):
    rows = read(path, ("vocab_size", "context"))
    if rows.keys() != {(v, c) for v in VOCABS for c in CONTEXTS}:
        raise ValueError("Expected all 20 vocabulary and context combinations")
    scores = {}
    for key, row in rows.items():
        values = [number(row, f"seed{s}") for s in SEEDS]
        if not (isclose(fmean(values), number(row, "mean_bpb")) and
                isclose(stdev(values), number(row, "sample_sd"))):
            raise ValueError(f"Inconsistent grid summary at {key}")
        scores[key] = values
    return scores


def curves(rows, grid):
    arms = ("fixed", "adaptive")
    if rows.keys() != {(s, a, r) for s in SEEDS for a in arms for r in ROUNDS}:
        raise ValueError("Each arm requires one baseline and six proposals per seed")
    original, common = {}, {}
    for i, seed in enumerate(SEEDS):
        for arm in arms:
            best = float("inf")
            for r in ROUNDS:
                row = rows[seed, arm, r]
                score = grid[int(row["vocab_size"]), int(row["context"])][i]
                best = min(best, score)
                value = number(row, "original_best_bpb")
                if r and value > original[seed, arm, r - 1]:
                    raise ValueError("Incumbent BPB increased")
                if not (isclose(score, number(row, "common_bpb")) and
                        isclose(best, number(row, "common_best_bpb"))):
                    raise ValueError("Grid and common-score trajectory disagree")
                original[seed, arm, r], common[seed, arm, r] = value, best
        if original[seed, "fixed", 0] != original[seed, "adaptive", 0]:
            raise ValueError("Expected a shared baseline")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.34))
    fig.subplots_adjust(left=.094, right=.917, top=.84, bottom=.225, wspace=.44)
    a.set_title("(a)  Search trajectories")
    b.set_title("(b)  Paired differences")
    for ax in (a, b):
        ax.axvspan(2.5, 4.5, color="#ecedef", zorder=-2)
        ax.grid(axis="y")
        ax.set(xticks=ROUNDS, xlim=(-.16, 6.16), xlabel="Proposal round")
    for arm, color, marker, ls in zip(arms, (BLUE, RED), ("o", "^"), ("-", "--")):
        means = [fmean(original[s, arm, r] for s in SEEDS) for r in ROUNDS]
        a.plot(ROUNDS, means, lw=1.28, color=color, ls=ls, marker=marker, ms=4.3,
               mfc="white" if arm == "fixed" else color, mew=.9)
        a.annotate(arm.capitalize(), (6, means[-1]), (7, 0), textcoords="offset points",
                   color=color, va="center", fontsize=9)
    a.set(ylabel="Mean best BPB", ylim=(1.472, 1.4803),
          yticks=[1.472, 1.474, 1.476, 1.478, 1.480])
    a.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    # Each common-score difference must be zero for the single line shown here.
    if any(common[s, "fixed", r] != common[s, "adaptive", r] for s in SEEDS for r in ROUNDS):
        raise ValueError("Common-score differences vary. Show each seed separately.")
    for s, marker, color in zip(SEEDS, ("o", "^", "s"), (BLUE, INK, GRAY)):
        gap = [1000 * (original[s, "fixed", r] - original[s, "adaptive", r]) for r in ROUNDS]
        b.plot(ROUNDS, gap, color=color, marker=marker, lw=1.05, ms=3.8,
               mfc="white", mew=.9)
        b.annotate(f"Seed {s}", (6, gap[-1]), (7, 0), textcoords="offset points",
                   color=color, va="center", fontsize=9)
    b.axhline(0, color=RED, ls=(0, (4, 2)), lw=1.1)
    b.annotate("Rescored", (6, 0), (7, 0), textcoords="offset points",
               color=RED, va="center", fontsize=9)
    b.set(ylabel=r"Fixed $-$ adaptive ($10^{-3}$ BPB)", ylim=(-.24, 4.05), yticks=range(5))
    return fig


def differences(grid, v):
    return [1000 * (x - y) for x, y in zip(grid[v, 512], grid[v, 1024])]


def heatmap(grid):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.84),
                               gridspec_kw={"width_ratios": [1.46, 1]})
    fig.subplots_adjust(left=.105, right=.913, top=.865, bottom=.185, wspace=.38)
    a.set_title("(a)  Mean development BPB")
    matrix = [[fmean(grid[v, c]) for c in CONTEXTS] for v in VOCABS]
    colors = LinearSegmentedColormap.from_list(
        "bpb", ["#10375c", "#5c7f9e", "#b2cee1", "#d7e5ef", "#f6f8fa"]
    )
    scale = Normalize(min(map(min, matrix)), max(map(max, matrix)))
    a.imshow(matrix, cmap=colors, norm=scale, aspect="auto", interpolation="none")
    for i, row in enumerate(matrix):
        for j, x in enumerate(row):
            a.text(j, i, f"{x:.4f}", va="center", ha="center", fontsize=10,
                   color="white" if scale(x) < .25 else INK)
    a.set_xticks(range(len(CONTEXTS)), [f"{c:,}" for c in CONTEXTS])
    a.set_yticks(range(len(VOCABS)), [f"{v:,}" for v in VOCABS])
    a.set_xticks([j + .5 for j in range(len(CONTEXTS) - 1)], minor=True)
    a.set_yticks([j + .5 for j in range(len(VOCABS) - 1)], minor=True)
    a.grid(which="minor", color="white", lw=.8)
    a.set_axisbelow(False)
    a.tick_params(which="both", length=0)
    a.spines[["left", "bottom"]].set_visible(False)
    a.set(xlabel="Training context (tokens)", ylabel="BPE vocabulary size")

    b.set_title("(b)  Within-seed contrasts")
    b.set(ylim=(-11, 13), yticks=[-10, -5, 0, 5, 10], xlim=(-.15, 1.12),
          xlabel="BPE vocabulary size", ylabel=r"$\Delta$BPB ($10^{-3}$)")
    b.set_xticks([0, 1], ["4,096", "6,144"])
    b.grid(axis="y")
    b.axhline(0, color=INK, ls=(0, (3, 2.5)), lw=.65)
    values = [differences(grid, v) for v in (4096, 6144)]
    for s, ys, marker, color in zip(SEEDS, zip(*values), ("o", "^", "s"), (BLUE, INK, GRAY)):
        b.plot([0, 1], ys, color=color, lw=.95, marker=marker, ms=4.5, mfc="white", mew=1)
        b.annotate(f"Seed {s}", (1, ys[1]), (7, -2 if s == 43 else 0),
                   textcoords="offset points", va="center", fontsize=9, color=color)
    means = list(map(fmean, values))
    b.plot([0, 1], means, color=RED, lw=1.48, marker="D", ms=3.6)
    b.annotate("Mean", (1, means[-1]), (7, 2.5), textcoords="offset points",
               color=RED, va="center", fontsize=9)
    return fig


def interaction(grid):
    """Show the 512 versus 1024 contrast at every vocabulary size."""
    fig, ax = plt.subplots(figsize=(7.2, 2.48))
    fig.subplots_adjust(left=.13, right=.975, top=.835, bottom=.21)
    ax.grid(axis="y")
    ax.axhline(0, color=INK, lw=.75, ls="--")
    deltas = [differences(grid, v) for v in VOCABS]
    for i, (s, marker, color) in enumerate(zip(SEEDS, ("o", "^", "s"), (BLUE, INK, GRAY))):
        ax.scatter([j + (i - 1) * .14 for j in range(len(VOCABS))], [d[i] for d in deltas],
                   facecolor="white", edgecolor=color, marker=marker, s=24, label=f"Seed {s}")
    ax.scatter(range(len(VOCABS)), list(map(fmean, deltas)), marker="_",
               s=120, linewidth=2, color=RED, label="Mean")
    ax.set_xticks(range(len(VOCABS)), [f"{v:,}" for v in VOCABS])
    ax.set(xlim=(-.5, len(VOCABS)-.5), xlabel="BPE vocabulary size",
           ylabel=r"$\mathrm{BPB}_{512} - \mathrm{BPB}_{1024}$ ($10^{-3}$)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.01), borderaxespad=0)
    return fig


def effects(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.44), sharey=True)
    fig.subplots_adjust(left=.11, right=.977, top=.845, bottom=.21, wspace=.12)
    for ax, key, levels, title, label in [
        (axes[0], "vocab_size", VOCABS, "(a)  Reference vocabulary = 8,192", "BPE vocabulary size"),
        (axes[1], "context", CONTEXTS, "(b)  Reference context = 1,024", "Training context (tokens)"),
    ]:
        means, sds = [[1000 * number(rows[key, x], f) for x in levels]
                      for f in ("delta_bpb", "delta_sd_bpb")]
        ax.set_title(title)
        ax.grid(axis="y")
        ax.axhline(0, color=INK, lw=.7, ls="--")
        ax.errorbar(range(len(levels)), means, yerr=sds, fmt="o", ms=4,
                    capsize=3, color=BLUE, lw=1, mfc="white")
        ax.set_xticks(range(len(levels)), [f"{x:,}" for x in levels])
        ax.set(xlim=(-.46, len(levels)-.54), xlabel=label, ylim=(-15, 23))
    axes[0].set_ylabel(r"Paired difference ($10^{-3}$ BPB)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/text"))
    parser.add_argument("--out", type=Path, default=Path("results/text"))
    args = parser.parse_args()
    folder = "tokenizer_context_grid"
    grid = grid_data(args.source / folder / "grid.csv")
    traces = read(args.source / "paired_search/common-scores.csv", ("seed", "arm", "round"))
    marginal = read(args.source / folder / "effects.csv", ("factor", "level"))
    with mpl.rc_context(STYLE):
        for name, fig in [
            ("paired_search/search_curves.png", curves(traces, grid)),
            (f"{folder}/heatmap.png", heatmap(grid)),
            (f"{folder}/interaction.png", interaction(grid)),
            (f"{folder}/effects.png", effects(marginal)),
        ]:
            path = args.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path)
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    main()
