import random
import sys
from collections import defaultdict
from hashlib import sha256
from statistics import mean

from scripts.replay.common import DOMAINS, ROOT, SELF, config, load


def replay_group(folder, domain, seed, model, arms, code, lib):
    loop, analysis = lib
    tables = DOMAINS
    signature = analysis.read_table(tables, domain)
    table, points, ys = loop.get_table(tables / (domain + ".json"))
    order = list(range(len(ys)))
    random.Random(loop.seed_for(domain, seed, "order")).shuffle(order)
    runs = {}
    effects = {}
    assert {p.stem for p in folder.glob("*.json")} == set(arms)
    for arm in arms:
        doc = load(folder / f"{arm}.json")
        assert (doc["model"], doc["seed"], doc["arm"], doc["budget"]) == (model, seed, arm, 20)
        analysis.audit(doc, signature)
        rows = doc["rows"]
        runs[arm] = rows
        assert [r["index"] for r in rows[:2]] == order[:2]
        if arm == "direct":
            assert doc["version"] == "direct-1" and rows[:3] == runs["rsi"][:3]
            for r in rows[3:]:
                assert config(r, table["axes"]) == points[r["index"]]
                assert r["calls"] and r["calls"][0]["raw"]
            continue
        assert (doc["domain"], doc["code_version"], doc["version"]) == (domain, code, "self-edit-2")
        if arm == "uniform":
            assert [r["index"] for r in rows] == order[:20]
            continue
        if arm == "gp":
            for i, r in enumerate(rows[2:], 2):
                fit = loop.gp_scores(table["axes"], points, rows[:i])
                used = {t["index"] for t in rows[:i]}
                assert r["index"] == max((j for j in order if j not in used), key=lambda j: fit[j])
            continue
        initial = rows[2]
        assert {k: v for k, v in initial.items() if k != "shared_initial"} == runs["rsi"][2]
        edits = changed = pool = 0
        for i, r in enumerate(rows[2:], 2):
            assert r["prediction"] in ("better", "worse")
            assert all(r[k].strip() for k in ("hypothesis", "reflection", "test", "program", "instruction"))
            previous = rows[i - 1] if i > 2 else initial
            active = {q["program"] for q in (previous, initial, r)}
            ranked = {
                program: loop.ranked(program, table["axes"], points, rows[:i], order) for program in active
            }
            ranking, levels = ranked[r["program"]]
            assert r["score_levels"] == levels and r["shortlist"] == ranking[: r["width"]]
            assert r["index"] == r["shortlist"][int(r["choice"]) - 1]
            assert r["initial_policy_shortlist"] == ranked[initial["program"]][0][: initial["width"]]
            if i > 2:
                before = ranked[previous["program"]][0]
                edits += int(previous["program"] != r["program"])
                changed += int(before != ranking)
                pool += int(set(before[: previous["width"]]) != set(r["shortlist"]))
        effects[arm] = (edits, changed, pool)
        if arm in ("fixed", "memory"):
            assert effects[arm] == (0, 0, 0)
    return runs, effects


def policies():
    print("\nEditable policies and direct choice")
    src = ROOT / "scripts/hypothesis_search"
    sys.path.insert(0, str(src))
    try:
        import analysis
        import loop
    finally:
        sys.path.pop(0)
    code = sha256((src / "loop.py").read_bytes() + (src / "policy.py").read_bytes()).hexdigest()
    arms = ["rsi", "fixed", "memory", "uniform", "gp"]
    models = {
        "qwen": "Qwen3-4B-Instruct-2507-Q4_K_M",
        "deepseek": "deepseek-flash / API / non-thinking",
        "astra": "gpt-6.3-astra / medium / codex-exec",
    }
    expect = {"qwen": (7, 6, 4), "deepseek": (10, 10, 10), "astra": (17, 17, 12)}
    selected = {
        "qwen": {"fixed": (165, 6), "memory": (165, 8), "rsi": (165, 8)},
        "deepseek": {"fixed": (166, 2), "memory": (166, 2), "rsi": (615, 19)},
        "astra": {"direct": (386, 16), "rsi": (386, 18)},
    }
    table = load(DOMAINS / "optimizer.json")["rows"]
    ys = [r["y"] for r in table]
    assert [1 + sum(y < ys[i] for y in ys) for i in (165, 615, 386)] == [26, 23, 1] and ys.count(
        min(ys)
    ) == 1
    for model, subset in [("qwen", arms), ("deepseek", arms[:3]), ("astra", ["rsi", "direct"])]:
        runs, effects = replay_group(
            SELF / "records" / model, "optimizer", 5120, models[model], subset, code, (loop, analysis)
        )
        assert effects["rsi"] == expect[model], (model, effects)
        for arm, (idx, t) in selected[model].items():
            winner = min(runs[arm], key=lambda q: q["bpb"])
            assert (winner["index"], winner["t"]) == (idx, t), (model, arm, winner["index"], winner["t"])
        if model == "astra":
            a, b = ([r["index"] for r in runs[k]] for k in ("direct", "rsi"))
            assert (
                len(set(a) & set(b)) == 19
                and sum(x == y for x, y in zip(a, b)) == 14
                and a[:13] == b[:13]
                and a[13] != b[13]
            )
        if model == "deepseek":
            assert all(r["x"][0] == "adamw" for arm in ("fixed", "memory") for r in runs[arm])

            def families(row):
                return {table[idx]["x"][0] for idx in row["shortlist"]}

            assert all(families(r) == {"adamw"} for arm in ("fixed", "memory") for r in runs[arm][2:])
            assert next(r["t"] for r in runs["rsi"][2:] if len(families(r)) == 5) == 5
            assert next(r["t"] for r in runs["rsi"] if r["x"][0] != "adamw") == 7
        print(f"  {model}  " + "  ".join(f"{k} {v[-1]['best']:.6f}" for k, v in runs.items()))
        print("    Program edits, ranking changes, shortlist changes", *effects["rsi"])
    study = SELF / "study/architecture-v2"
    for domain, n in [("blocks72", 5), ("blocks", 6)]:
        folder = study / "runs" / domain
        assert sorted(int(p.name) for p in folder.iterdir()) == list(range(5120, 5120 + n))
        scores = defaultdict(list)
        for seed in range(5120, 5120 + n):
            runs, _ = replay_group(
                folder / str(seed), domain, seed, models["qwen"], arms, code, (loop, analysis)
            )
            for arm, h in runs.items():
                scores[arm].append(h[-1]["best"])
        print(f"  {domain} {n} paired seeds  " + "  ".join(f"{a} {mean(scores[a]):.6f}" for a in arms))
    recalculated = analysis.analyze(study / "runs", DOMAINS)
    assert not recalculated["invalid_runs"] and not recalculated["excluded_pairs"]
    assert len(recalculated["pairs"]) == 11 and all(r["q3_match"] for r in recalculated["pairs"])
    assert recalculated == load(SELF / "analysis/architecture-v2.json")
    print("  Verified 10 optimizer trajectories and 55 trajectories in 11 five-arm groups.")
