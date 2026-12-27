import math
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from scripts.optimizer_harness.search import Domain, blank
from scripts.replay.common import (
    CLIENTS,
    OPT,
    check_domain,
    close,
    flips,
    load,
    paired,
    read,
)


def verify_optimizer_scores():
    meta = load(OPT / "holdout.json")["files"]
    weights = [int(meta[f"new{i}.txt"]["bytes"]) for i in range(1, 9)]
    assert sum(weights) == 1050366
    scored = read(OPT / "holdout_scores.csv")
    assert len(scored) == 163
    by_id = {}
    for r in scored:
        close(r["fresh"], sum(w * float(r[f"block{i}"]) for i, w in enumerate(weights, 1)) / sum(weights))
        assert math.isfinite(float(r["confirm"]))
        by_id[int(r["index"])] = float(r["fresh"])
    assert len(by_id) == 163
    observed = defaultdict(list)
    for r in read(OPT / "queries.csv"):
        observed[r["mode"], r["arm"], r["seed"]].append(r)
    for t in read(OPT / "trajectories.csv"):
        rows = observed[t["mode"], t["arm"], t["seed"]]
        assert len(rows) == len({r["index"] for r in rows}) == 20
        winner = min(rows, key=lambda x: float(x["bpb"]))
        close(t["fresh"], by_id[int(winner["index"])])
    print("163 optimizer scores from 8 byte-weighted blocks, with all 378 selections checked.")


def optimizer():
    print("\nOptimizer comparisons")
    rows = {(t["mode"], t["arm"], t["seed"]): t for t in read(OPT / "trajectories.csv")}
    assert len(rows) == 378
    for mode, expected, single in [
        ("step", 1.00, 60),
        ("named", 2.25, 26),
        ("named_gp", 4.58, 0),
        ("native", 2.28, 12),
    ]:
        counts = [int(r["families"]) for (m, a, _), r in rows.items() if m == mode and a in CLIENTS]
        assert len(counts) == (18 if mode == "native" else 60)
        assert round(mean(counts), 2) == expected and counts.count(1) == single
        print(f"  {mode} client coverage {mean(counts):.2f} of 5 families")
    contrasts = read(OPT / "paired.csv")
    assert len(contrasts) == 126
    for t in contrasts:
        paired(rows, (t["mode"], t["method"]), (t["mode"], t["comparison"]), t)
    a, b = [
        [float(rows[m, arm, str(s)]["fresh"]) for s in range(5120, 5130)]
        for m, arm in [("named_gp", "codex"), ("named", "evolve")]
    ]
    diff = np.asarray(a) - np.asarray(b)
    p = np.mean(np.abs(flips(10) @ diff) >= abs(sum(diff)) - 1e-12)
    assert (round(mean(a), 6), round(mean(b), 6), p) == (1.414970, 1.415436, 0.7109375)
    for t in read(OPT / "session_pairs.csv"):
        for mode in ("native", "step"):
            for k in ("bpb20", "fresh"):
                close(t[f"{mode}_{k}"], rows[mode, t["arm"], t["seed"]][k])
        close(t["diff"], float(t["native_bpb20"]) - float(t["step_bpb20"]))
    groups = defaultdict(list)
    for q in read(OPT / "queries.csv"):
        if q["mode"] == "step" and q["arm"] == "evolve":
            groups[int(q["seed"])].append(q)
    counts = Counter()
    for seed, run in groups.items():
        d = Domain(seed)
        h = []
        for t, q in enumerate(run, 1):
            score = float(q["bpb"])
            idx = int(q["index"])
            better = bool(h) and score < min(r["bpb"] for r in h)
            if t >= 3:
                pool = d.task("fixed", h, blank())["pool"]
                counts["total"] += 1
                counts["outside"] += idx not in pool
                counts["improved"] += better
                counts["improved_outside"] += better and idx not in pool
            h.append(
                {
                    "code": q["code"],
                    "index": idx,
                    "bpb": score,
                    "improved": better,
                    "success": q["if_better"],
                    "failure": q["if_worse"],
                }
            )
    assert counts == {"total": 180, "outside": 141, "improved": 23, "improved_outside": 18}, counts
    print("  Of 23 improvements after query 2, 18 were outside the fixed shortlist on the same history.")
    table = read(OPT / "measurements.csv")
    check_domain("optimizer", table, ("optimizer", "matrix_lr_scale", "recipe"), "val_bpb")
