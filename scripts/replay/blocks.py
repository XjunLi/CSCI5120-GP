import math
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np

from scripts.blocks_lookup import search as policy
from scripts.replay.common import (
    BLK,
    CLIENTS,
    GRID,
    SEEDS,
    check_domain,
    close,
    config,
    load,
    paired,
    read,
)

AXES = ("kv_heads", "window_pattern", "mlp", "value_gate")
WIDE = AXES[:3] + ("expansion",) + AXES[3:]


def training():
    print("\nBlock architectures")
    trials = read(BLK / "blocks-study/trials.csv")
    initial = read(BLK / "blocks-study/all_valid.csv")
    small = read(GRID / "measurements.csv")
    wide = read(BLK / "blocks-wide/ranking.csv")
    assert list(map(len, (trials, initial, small, wide))) == [39, 45, 216, 1080]
    assert all(
        int(t["tokens"]) == 23920640
        and int(t["steps"]) == 730
        and t.get("status", "ok") == "ok"
        and 0 < int(t.get("artifact_bytes") or t["bytes"]) <= 16000000
        for t in initial + small + wide + trials
    )
    old = {q["model_sha256"]: q for q in initial}
    lookup = {q["sha256"]: q for q in small}
    full = {q["sha256"]: q for q in wide}
    assert [len(d) for d in (old, lookup, full)] == [45, 216, 1080]
    assert len(old.keys() & lookup.keys()) == 31 and len(full.keys() & lookup.keys()) == 72
    assert len(old.keys() | lookup.keys() | full.keys()) == 1238
    assert all(len(k) == 64 for k in old.keys() | lookup.keys() | full.keys())
    for source, dest, extra in [(old, lookup, 0), (lookup, full, 6433)]:
        for key, q in dest.items():
            assert (q["origin"] != "new") == (key in source)
            if key not in source:
                continue
            prev = source[key]
            assert config(prev, ("seed",) + AXES) == config(q, ("seed",) + AXES)
            assert q.get("expansion", "4") == "4" and q["params"] == (
                prev.get("parameters") or prev["params"]
            )
            close(q["bpb"], prev.get("val_bpb") or prev["bpb"])
            assert int(q["bytes"]) == int(prev.get("artifact_bytes") or prev["bytes"]) + extra
    assert {(q["seed"], int(q["index"])) for q in small} == set(product(SEEDS, range(72)))
    assert {(q["seed"], int(q["index"])) for q in wide} == set(product(("42",), range(1080)))
    for rows, axes, dims in [(small, AXES, (3, 4, 3, 2)), (wide, WIDE, (3, 4, 5, 3, 6))]:
        assert tuple(len({q[k] for q in rows}) for k in axes) == dims
        assert len({config(q, axes + ("seed",)) for q in rows}) == len(rows)
    frozen = {
        "unique_layers": 6,
        "repeats": 1,
        "optimizer": "muon_adamw",
        "matrix_lr_scale": 1.0,
        "weight_decay": 0.2,
        "warmdown": 0.5,
        "vocab_size": 8192,
        "context": 1024,
    }
    for rows, axes, plan in [
        (small, AXES, load(GRID / "plan.json")["design"]),
        (wide, WIDE, load(BLK / "blocks-wide/plan.json")["configs"]),
    ]:
        for row in rows:
            design = plan[int(row["index"])]
            assert {k: v for k, v in design.items() if k not in axes} == frozen
            assert tuple(str(design[k]) for k in axes) == config(row, axes)
    records = {(r["seed"], r["record"]): r for r in initial}
    for r in trials:
        s = r["seed"]
        path = "baseline.json" if r["arm"] == "baseline" else f"{r['arm']}/trial-{int(r['round']):02d}.json"
        src = records[s, f"blocks-{s}/{path}"]
        assert config(src, AXES + ("val_bpb", "parameters")) == config(r, AXES + ("val_bpb", "parameters"))
    pairs = {}
    for arm in ("fixed", "adaptive"):
        pairs[arm] = []
        for seed in SEEDS:
            group = [r for r in trials if r["arm"] in ("baseline", arm) and r["seed"] == seed]
            assert sorted(int(r["round"]) for r in group) == list(range(7))
            pairs[arm].append(min(float(r["val_bpb"]) for r in group))
    a, b = pairs["fixed"], pairs["adaptive"]
    assert (round(mean(a), 6), round(mean(b), 6), sum(x > y for x, y in zip(a, b))) == (
        1.474678,
        1.473593,
        2,
    )
    top2 = [
        mean(
            min(
                float(r["val_bpb"])
                for r in trials
                if r["arm"] in ("baseline", arm) and r["seed"] == s and int(r["round"]) <= 2
            )
            for s in SEEDS
        )
        for arm in ("fixed", "adaptive")
    ]
    assert round(top2[0] - top2[1], 6) == 0.000424
    print(f"  Six rounds   fixed {mean(a):.6f}   adaptive {mean(b):.6f}   gain {mean(a) - mean(b):+.6f}")
    print("  45 initial + 185 new + 1,008 new = 1,238 block runs.")
    best = min(wide, key=lambda r: float(r["bpb"]))
    assert best["index"] == "467" and config(best, WIDE) == ("2", "SL", "relu2", "4", "output")
    close(best["bpb"], 1.4644026351991066)
    print("  Wide grid minimum", best["index"], *config(best, WIDE), best["bpb"])
    check_domain("blocks72", [q for q in small if q["seed"] == "42"], AXES, "bpb")
    check_domain("blocks", wide, WIDE, "bpb")
    contrast(small, AXES, "value_gate", "constant", "learned", 0.007139, 100, 36)
    contrast(small, AXES, "mlp", "gelu", "relu2", 0.012771, 68, 24)
    contrast(small, AXES, "mlp", "swiglu", "relu2", 0.008285, 67, 24)
    contrast(small, AXES, "kv_heads", "4", "1", 0.009429, 64, 24, 22)
    contrast(small, AXES, "kv_heads", "2", "1", 0.002756, 43, 24, 18)
    contrast(wide, WIDE, "mlp", "gelu", "relu2", 0.012346, 202, 216)
    contrast(wide, WIDE, "value_gate", "constant", "learned", 0.009390, 170, 180)
    contrast(wide, WIDE, "value_gate", "output", "learned", 0.002460, 124, 180)
    return {(t["seed"], int(t["index"])): t for t in small}


def contrast(rows, axes, axis, a, b, delta, wins, n, mean_wins=None):
    others = tuple(k for k in axes if k != axis)
    pairs = defaultdict(dict)
    for r in rows:
        pairs[config(r, others), r["seed"]][r[axis]] = float(r["bpb"])
    matched = defaultdict(list)
    for (x, s), p in pairs.items():
        matched[x].append(p[a] - p[b])
    d = [p[a] - p[b] for p in pairs.values()]
    assert len(matched) == n and sum(x > 0 for x in d) == wins and round(mean(d), 6) == delta, (
        a,
        b,
        mean(d),
        len(matched),
        sum(x > 0 for x in d),
    )
    if axes == AXES:
        assert all(len(g) == 3 for g in matched.values())
        assert sum(mean(g) > 0 for g in matched.values()) == (n if mean_wins is None else mean_wins)
    print(f"  {a} minus {b} {mean(d):+.6f}   {wins}/{len(d)} positive differences")


def replay_blocks(groups):
    design = load(GRID / "plan.json")["design"]
    events = 0
    audited = 0
    for (group, arm, seed), queries in groups.items():
        d = policy.Domain(int(seed), design)
        state = policy.blank()
        h = []
        for q in queries:
            idx = int(q["index"])
            assert q["code"] == d.codes[idx]
            if group != "step" and arm in policy.POLICIES:
                continue
            if arm in policy.BASELINES:
                assert d.propose_baseline(arm, h) == idx
            else:
                task = d.task("fixed" if group == "named_gp" else arm, h, state)
                assert idx in task["pool"]
                if group == "step":
                    assert q["route"] == task["effective"]
            y = float(q["bpb"])
            improved = bool(h) and y < min(t["bpb"] for t in h)
            h.append(
                {
                    "index": idx,
                    "code": d.codes[idx],
                    "bpb": y,
                    "improved": improved,
                    "success": q.get("success"),
                    "failure": q.get("failure"),
                }
            )
            state, event = policy.transition(arm, int(seed), state, h)
            if group == "step":
                assert q["after"] == state["active"] and q["decision"] == (event["action"] if event else "")
                events += int(bool(event))
            audited += 1
    assert events == 360 and audited == 6760
    print(f"  Replayed {events} main-study rule events and checked eligibility for {audited:,} decisions.")


def architecture(lookup):
    print("\nArchitecture comparisons")
    scores = {i: float(lookup["42", i]["bpb"]) for i in range(72)}
    ordered = sorted(scores, key=scores.get)
    for i in scores:
        assert len({config(lookup[s, i], AXES) for s in SEEDS}) == 1
    hold = load(GRID / "holdout.json")["files"]
    weights = [hold[f"new{k}.txt"]["bytes"] for k in range(1, 9)]
    fresh = {}
    locks = {}
    groups = defaultdict(list)
    for folder in (GRID, GRID / "extra"):
        lock = load(folder / "locked.json")
        locks.update(lock["nominees"])
        for r in read(folder / "holdout_scores.csv"):
            i = int(r["index"])
            assert lock["models"][str(i)] == lookup["42", i]["sha256"]
            close(r["dev"], scores[i])
            y = math.fsum(float(r[f"new{k}"]) * v for k, v in enumerate(weights, 1)) / sum(weights)
            close(r["fresh"], y)
            close(fresh.setdefault(i, y), y)
        for r in read(folder / "queries.csv"):
            groups[r.get("group", "step"), r["arm"], r["seed"]].append(r)
    assert len(fresh) == 17 and len(groups) == 378
    replay_blocks(groups)
    rows = {(r["group"], r["arm"], r["seed"]): r for r in read(GRID / "extra/trajectories.csv")}
    assert set(rows) == set(groups)
    for (group, arm, seed), q in groups.items():
        idx = [int(r["index"]) for r in q]
        assert len(idx) == len(set(idx)) == 20
        best = np.minimum.accumulate([scores[i] for i in idx])
        for t, r in enumerate(q):
            assert int(r["turn"]) == t + 1
            close(r["bpb"], scores[idx[t]])
            close(r["best"], best[t])
        win = min(idx, key=scores.get)
        key = f"{seed}-{arm}" if group == "step" else f"{group}-{seed}-{arm}"
        assert locks[key] == win
        if key + "-6" in locks:
            assert locks[key + "-6"] == min(idx[:6], key=scores.get)
        exp = {
            "best6": best[5],
            "best20": best[-1],
            "regret": best[-1] - scores[ordered[0]],
            "average_regret": np.mean(best - scores[ordered[0]]),
            "hit1": int(win == ordered[0]),
            "hit10": int(win in ordered[:10]),
            "fresh": fresh[win],
            "transfer": mean(float(lookup[s, win]["bpb"]) for s in ("43", "44")),
        }
        for field, axis in zip(("kv_levels", "window_levels", "mlp_levels", "gate_levels"), AXES):
            exp[field] = len({lookup["42", i][axis] for i in idx})
        for k, value in exp.items():
            close(value, rows[group, arm, seed][k])
    summaries = read(GRID / "extra/summary.csv")
    assert len(summaries) == 42
    hits = [
        sum(int(r["hit1"]) for (g, a, s), r in rows.items() if a in CLIENTS and g == m)
        for m in ("step", "named", "named_gp")
    ]
    assert hits == [19, 22, 39]
    assert sum(int(r["kv_levels"]) == 1 for (g, a, s), r in rows.items() if g == "native") == 17
    for summary in summaries:
        sub = [r for (g, a, s), r in rows.items() if (g, a) == (summary["group"], summary["arm"])]
        assert len(sub) == int(summary["count"])
        for k in exp:
            close(summary[k], mean(float(t[k]) for t in sub))
    primary = read(GRID / "paired.csv")
    extra = read(GRID / "extra/paired.csv")
    assert len(primary) == 48 and len(extra) == 96
    for t in primary:
        paired(rows, ("step", t["arm"]), ("step", t["reference"]), t)
    for t in extra:
        paired(rows, (t["group"], t["arm"]), (t["reference_group"], t["reference_arm"]), t)
    print("  378 trajectories, 7,560 queries, 17 fresh-text scores and 144 paired tests")
