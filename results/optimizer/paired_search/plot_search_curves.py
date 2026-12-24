import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "trials-42-44.csv").open() as f:
    rows = list(csv.DictReader(f))

# Build best-so-far curves per (seed, arm)
baselines = {}
trials = defaultdict(dict)
for r in rows:
    s = int(r["seed"])
    arm = r["arm"]
    rd = int(r["round"])
    bpb = float(r["val_bpb"])
    kept = r["kept"] == "True"
    if arm == "baseline":
        baselines[s] = bpb
    else:
        trials[(s, arm)][rd] = (bpb, kept)

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), sharey=False)
fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.18, wspace=0.25)
fig.text(0.05, 0.935, "Paired 6-turn optimizer search curves (Fixed vs Adaptive)", fontsize=16.5, weight="bold", color="#152943")
fig.text(0.05, 0.875, "Best-so-far development BPB across rounds 0–6  /  Qwen3-8B-Q4_K_M  /  730 updates & 23.92M tokens per model", fontsize=10.2, color="#455a70")

colors = {"fixed": "#1f5aa6", "adaptive": "#cb5724"}
markers = {"fixed": "o", "adaptive": "D"}
labels = {"fixed": "Fixed", "adaptive": "Adaptive"}

handles, leg_labels = [], []
for idx, (ax, s) in enumerate(zip(axes, (42, 43, 44))):
    b0 = baselines[s]
    ymin, ymax = b0, b0
    for arm in ("fixed", "adaptive"):
        xs = list(range(7))
        ys = [b0]
        cur = b0
        kept_pts = []
        for rd in range(1, 7):
            val, kept = trials[(s, arm)][rd]
            if kept and val < cur:
                cur = val
                kept_pts.append((rd, cur))
            ys.append(cur)
        ymin = min(ymin, min(ys))
        ymax = max(ymax, max(ys))
        ln, = ax.plot(xs, ys, color=colors[arm], marker=markers[arm], lw=2.3, ms=5.5, label=labels[arm], zorder=4)
        if idx == 0:
            handles.append(ln)
            leg_labels.append(labels[arm])

    pad = (ymax - ymin) * 0.22 + 0.0005
    ax.set_ylim(ymin - pad * 0.8, ymax + pad * 1.15)
    # Round 2 (rule written) and Round 4 (rule kept/reverted)
    ax.axvline(2, color="#6b7c93", ls="--", lw=1.1, alpha=0.75)
    ax.axvline(4, color="#008276", ls=":", lw=1.3, alpha=0.85)
    y_top = ymax + pad * 0.92
    ax.text(2.08, y_top, "R2: rule\nwritten", fontsize=7.8, color="#455a70", va="top")
    # In all 3 seeds, adaptive kept a gain in round 4 (rounds 3-4 had >=1 improvement) -> rule kept!
    ax.text(4.08, y_top, "R4: rule\nkept", fontsize=7.8, color="#006b61", va="top")

    diff = trials[(s, "fixed")][6]  # compute final best diff
    f_best = min([b0] + [v for v, k in trials[(s, "fixed")].values() if k])
    a_best = min([b0] + [v for v, k in trials[(s, "adaptive")].values() if k])
    delta = f_best - a_best
    winner = "Adaptive" if delta > 0 else "Fixed"
    ax.set_title(f"Seed {s}  (Δ = {delta:+.5f}, {winner})", loc="left", fontsize=10.5, weight="bold", color="#152943", pad=6)
    ax.set_xticks(range(7))
    ax.set_xlabel("Search round (0 = shared baseline)", fontsize=9.2)
    if idx == 0:
        ax.set_ylabel("Best-so-far dev BPB (lower is better)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)

fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.848), ncol=2, frameon=False, fontsize=10.2)
fig.text(0.05, 0.035, "3-seed mean: Baseline 1.475136  |  Fixed 1.469096  |  Adaptive 1.469072  (Fixed − Adaptive = +0.000024 BPB, 1/3 Adaptive wins; confirmation split untouched).", fontsize=9, color="#455a70")
fig.savefig(root / "search_curves.png", dpi=180)
plt.close(fig)
print("Generated search_curves.png")
