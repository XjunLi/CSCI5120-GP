import csv
import statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent

with (root / "trials.csv").open() as f:
    trials = list(csv.DictReader(f))
with (root / "by_method.csv").open() as f:
    by_method = list(csv.DictReader(f))

assert len(trials) == 270
assert all(r["status"] == "ok" and int(r["steps"]) == 730 and int(r["tokens"]) == 23920640 for r in trials)

data = {}
opt_lrs = defaultdict(set)
for r in trials:
    opt = r["optimizer"]
    lr = float(r["lr"])
    wd = float(r["warmdown"])
    seed = int(r["seed"])
    data[(opt, lr, wd, seed)] = {
        "bpb": float(r["bpb"]),
        "sec": float(r["seconds"]),
        "mib": float(r["peak_mib"]),
    }
    opt_lrs[opt].add(lr)
for k in opt_lrs:
    opt_lrs[k] = sorted(opt_lrs[k])

LABELS = {
    "normuon": "NorMuon",
    "enhanced": "Enhanced Muon",
    "muon_pe": "Muon (PE)",
    "soap": "SOAP*",
    "adamw": "AdamW",
    "lion": "Lion",
}
COLORS = {
    "normuon": "#008276",
    "enhanced": "#1f5aa6",
    "muon_pe": "#5b8fd9",
    "soap": "#c95b26",
    "adamw": "#7a5195",
    "lion": "#a63a50",
}
ORDER = ["normuon", "enhanced", "muon_pe", "soap", "adamw", "lion"]
WDS = [0.25, 0.5, 0.75]
WD_COLORS = {0.25: "#cb5724", 0.5: "#3358ae", 0.75: "#008276"}
WD_MARKERS = {0.25: "s", 0.5: "o", 0.75: "D"}

# ---------------------------------------------------------
# Figure 1: 6-Optimizer Comparison (Best Mean, Held-Seed, Time)
# ---------------------------------------------------------
bm_map = {r["optimizer"]: r for r in by_method}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.32, 1.0]})
fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.19, wspace=0.25)
fig.text(0.05, 0.925, "Optimizer comparison under fixed 23.92M-token budget", fontsize=17, weight="bold", color="#152943")
fig.text(0.05, 0.865, "Best 3-seed mean & leave-one-seed-out development BPB (lower is better)  /  730 updates per model", fontsize=10.5, color="#455a70")

x = np.arange(len(ORDER))
w = 0.36
means = [float(bm_map[o]["mean_bpb"]) for o in ORDER]
sds = [float(bm_map[o]["sample_sd"]) for o in ORDER]
held = [float(bm_map[o]["held_seed_mean"]) for o in ORDER]
cols = [COLORS[o] for o in ORDER]

b1 = ax1.bar(x - w/2, means, width=w, yerr=sds, capsize=3.5, color=cols, alpha=0.92, label="Best 3-seed mean (±SD)")
b2 = ax1.bar(x + w/2, held, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.4, hatch="//", label="Held-seed selection mean")

for rect, val, sd in zip(b1, means, sds):
    ax1.text(rect.get_x() + rect.get_width()/2, val + sd + 0.006, f"{val:.4f}",
             ha="center", va="bottom", fontsize=8.3, color="#152943", weight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([LABELS[o] for o in ORDER], fontsize=9.3)
ax1.set_ylim(1.44, 1.78)
ax1.set_ylabel("Development BPB (lower is better)")
ax1.set_title("A. Best BPB & seed-selection stability", loc="left", fontsize=11.5, weight="bold", color="#152943", pad=8)
ax1.grid(axis="y", alpha=0.22)
ax1.spines[["top", "right"]].set_visible(False)
ax1.legend(frameon=False, loc="upper left", fontsize=9)

# Panel B: Efficiency frontier with clean leader arrows
callout_pos = {
    "lion": (68.0, 1.648),
    "adamw": (69.5, 1.545),
    "soap": (72.2, 1.565),
    "muon_pe": (70.4, 1.503),
    "enhanced": (71.2, 1.477),
    "normuon": (70.0, 1.451),
}
for o in ORDER:
    med_s = st.median(v["sec"] for (opt,_,_,_), v in data.items() if opt == o)
    m_bpb = float(bm_map[o]["mean_bpb"])
    vram = max(v["mib"] for (opt,_,_,_), v in data.items() if opt == o)
    ax2.scatter(med_s, m_bpb, s=105, color=COLORS[o], edgecolor="white", linewidth=1.2, zorder=5)
    tx, ty = callout_pos[o]
    ax2.annotate(
        f"{LABELS[o]} ({med_s:.1f}s, {vram/1024:.2f}GB)",
        xy=(med_s, m_bpb),
        xytext=(tx, ty),
        fontsize=8.3,
        color="#152943",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#8a99a8", lw=0.9, shrinkA=2, shrinkB=5),
    )

ax2.set_xlabel("Median training time per 730-step run (seconds)")
ax2.set_ylabel("Best 3-seed mean BPB")
ax2.set_xlim(64.0, 80.5)
ax2.set_ylim(1.438, 1.678)
ax2.set_title("B. Accuracy vs wall-clock efficiency", loc="left", fontsize=11.5, weight="bold", color="#152943", pad=8)
ax2.grid(alpha=0.22)
ax2.spines[["top", "right"]].set_visible(False)

fig.text(0.05, 0.035, "*SOAP optimal LR (0.01) lies on the upper search boundary; warmdown optima lie on 0.75 (Muon family) vs 0.25 (SOAP/AdamW/Lion). All 270 runs verified.", fontsize=9, color="#455a70")
fig.savefig(root / "optimizer_comparison.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# Figure 2: 2x3 LR x Warmdown Interaction (Warmdown Reversal!)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.1))
fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.11, hspace=0.40, wspace=0.24)
fig.text(0.05, 0.945, "Optimizer–schedule coupling: opposite warmdown regimes across optimizer families", fontsize=16.5, weight="bold", color="#152943")
fig.text(0.05, 0.895, "Muon variants improve with early warmdown (0.75: 44/45 wins vs 0.25)  |  SOAP, AdamW & Lion prefer late warmdown (0.25: 45/45 wins vs 0.75)", fontsize=10.2, color="#455a70")

panel_order = ["muon_pe", "normuon", "enhanced", "soap", "adamw", "lion"]
handles, labels = [], []
for idx, (ax, opt) in enumerate(zip(axes.flat, panel_order)):
    lrs = opt_lrs[opt]
    xs = np.arange(len(lrs))
    for wd in WDS:
        ys = [st.mean(data[(opt, lr, wd, s)]["bpb"] for s in (42, 43, 44)) for lr in lrs]
        line, = ax.plot(xs, ys, label=f"Warmdown {wd:g}", color=WD_COLORS[wd], marker=WD_MARKERS[wd], lw=2.2, ms=5.5)
        if idx == 0:
            handles.append(line)
            labels.append(f"Warmdown {wd:g}")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{lr:g}" for lr in lrs], fontsize=8.8)
    ax.set_xlabel("Matrix learning rate", fontsize=9)
    if idx % 3 == 0:
        ax.set_ylabel("Mean dev BPB", fontsize=9.5)
    fam = "best wd = 0.75" if idx < 3 else "best wd = 0.25"
    ax.set_title(f"{LABELS[opt]}  ({fam})", loc="left", fontsize=10.8, weight="bold", color="#152943", pad=6)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    if idx < 3:
        ax.set_ylim(1.464, 1.512)

fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=3, frameon=False, fontsize=10.2)
fig.text(0.05, 0.022, "Each point is the mean development BPB over seeds 42, 43, 44 (270 total runs, 23,920,640 tokens/run). Non-matrix parameters use pinned AdamW.", fontsize=9, color="#455a70")
fig.savefig(root / "warmdown_reversal.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# Figure 3: Muon Mechanism Ablation (unchanged, already crisp)
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1))
fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.19, wspace=0.26)
fig.text(0.05, 0.925, "Decomposing Enhanced Muon: variance reduction vs cautious weight decay", fontsize=16.5, weight="bold", color="#152943")
fig.text(0.05, 0.865, "Paired BPB gains across 45 runs per variant (5 LRs × 3 warmdowns × 3 seeds)  /  Positive = improvement", fontsize=10.2, color="#455a70")

lrs = opt_lrs["normuon"]
xs = np.arange(len(lrs))
w = 0.35

for opt, ls, mk in [("muon_pe", "--", "s"), ("normuon", "-", "o"), ("enhanced", "-", "D")]:
    ys = [st.mean(data[(opt, lr, 0.75, s)]["bpb"] for s in (42, 43, 44)) for lr in lrs]
    es = [st.stdev(data[(opt, lr, 0.75, s)]["bpb"] for s in (42, 43, 44)) for lr in lrs]
    ax1.errorbar(xs, ys, yerr=es, capsize=3, label=LABELS[opt], color=COLORS[opt], ls=ls, marker=mk, lw=2.3, ms=6)
ax1.set_xticks(xs)
ax1.set_xticklabels([f"{lr:g}" for lr in lrs])
ax1.set_xlabel("Matrix learning rate (at warmdown = 0.75)")
ax1.set_ylabel("Mean dev BPB (±SD)")
ax1.set_title("A. Muon variants at optimal warmdown (0.75)", loc="left", fontsize=11, weight="bold", color="#152943", pad=8)
ax1.grid(axis="y", alpha=0.22)
ax1.spines[["top", "right"]].set_visible(False)
ax1.legend(frameon=False, loc="upper center")

vr_gains = []
cwd_gains = []
for lr in lrs:
    vr_gains.append(st.mean(data[("muon_pe", lr, wd, s)]["bpb"] - data[("normuon", lr, wd, s)]["bpb"] for wd in WDS for s in (42,43,44)))
    cwd_gains.append(st.mean(data[("normuon", lr, wd, s)]["bpb"] - data[("enhanced", lr, wd, s)]["bpb"] for wd in WDS for s in (42,43,44)))

b_vr = ax2.bar(xs - w/2, [g*1000 for g in vr_gains], width=w, color="#008276", alpha=0.9, label="+ NorMuon variance reduction (muon_pe → normuon)")
b_cwd = ax2.bar(xs + w/2, [g*1000 for g in cwd_gains], width=w, color="#1f5aa6", alpha=0.9, label="+ Cautious weight decay (normuon → enhanced)")
ax2.axhline(0, color="#333333", lw=1.0)
for rect, val in zip(b_vr, vr_gains):
    va = "bottom" if val >= 0 else "top"
    off = 0.35 if val >= 0 else -0.35
    ax2.text(rect.get_x() + rect.get_width()/2, val*1000 + off, f"{val*1000:+.1f}", ha="center", va=va, fontsize=8, color="#005a52", weight="bold")
for rect, val in zip(b_cwd, cwd_gains):
    va = "bottom" if val >= 0 else "top"
    off = 0.35 if val >= 0 else -0.35
    ax2.text(rect.get_x() + rect.get_width()/2, val*1000 + off, f"{val*1000:+.1f}", ha="center", va=va, fontsize=8, color="#153c73", weight="bold")

ax2.set_xticks(xs)
ax2.set_xticklabels([f"{lr:g}" for lr in lrs])
ax2.set_xlabel("Matrix learning rate")
ax2.set_ylabel("Mean paired BPB gain (×10⁻³ BPB, higher = better)")
ax2.set_title("B. Marginal component gain vs learning rate", loc="left", fontsize=11, weight="bold", color="#152943", pad=8)
ax2.set_ylim(-5.5, 16.5)
ax2.grid(axis="y", alpha=0.22)
ax2.spines[["top", "right"]].set_visible(False)
ax2.legend(frameon=False, loc="upper left", fontsize=8.5)

fig.text(0.05, 0.035, "Variance reduction helps across LR ≥ 0.04 (34/36 wins); cautious WD hurts at LR ≤ 0.04 (3/18 wins) but stabilizes high LR ≥ 0.06 (22/27 wins).", fontsize=9, color="#455a70")
fig.savefig(root / "muon_ablation.png", dpi=180)
plt.close(fig)
print("Regenerated figures.")
