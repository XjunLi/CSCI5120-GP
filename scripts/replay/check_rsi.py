"""Replay the recorded decisions in the browser demo using the original histories."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import itertools

from scripts.optimizer_harness.search import Domain, blank, transition
from scripts.replay.common import DOMAINS, OPT, RESULTS, ROOT, SEEDS, SELF, close, read


def experiment_data():
    html = (ROOT / "demo/index.html").read_text(encoding="utf8")

    def data(key):
        marker = rf'<script\b(?=[^>]*\bid=["\']{key}["\'])[^>]*>(.*?)</script>'
        result = re.search(marker, html, re.DOTALL)
        assert result, f"Missing demo section: {key}"
        return json.loads(result.group(1))

    return data("records"), data("programs")


def verify_replay():
    p = RESULTS / "text"
    proposals = read(p / "paired_search/trials-42-44.csv")
    grid = read(p / "tokenizer_context_grid/trials.csv")

    def key(r):
        return r["seed"], r["vocab_size"], r["context"]

    common = {key(r): float(r["val_bpb"]) for r in grid}
    assert len(common) == len(grid) == 60
    gaps = defaultdict(list)
    audit = read(p / "paired_search/common-scores.csv")
    logged = {(x["seed"], x["arm"], int(x["round"])): x for x in audit}
    assert len(logged) == len(audit) == 42
    for seed in SEEDS:
        arms = {}
        for arm in ["fixed", "adaptive"]:
            rows = [r for r in proposals if r["seed"] == seed and r["arm"] in ("baseline", arm)]
            rows.sort(key=lambda r: int(r["round"]))
            assert [int(r["round"]) for r in rows] == list(range(7))
            assert key(rows[1])[1:] == ("6144", "1024")
            for t, r in enumerate(rows):
                target = logged[seed, arm, t]
                assert key(target) == key(r)
                close(target["common_bpb"], common[key(r)])
                close(target["original_best_bpb"], min(float(x["val_bpb"]) for x in rows[: t + 1]))
                close(target["common_best_bpb"], min(common[key(x)] for x in rows[: t + 1]))
            arms[arm] = rows
        a, b = arms["fixed"], arms["adaptive"]
        for t in range(7):
            fixed = logged[seed, "fixed", t]
            adaptive = logged[seed, "adaptive", t]
            close(fixed["common_best_bpb"], adaptive["common_best_bpb"])
            gaps[t].append(float(fixed["original_best_bpb"]) - float(adaptive["original_best_bpb"]))
        if seed == "42":
            assert float(a[1]["val_bpb"]) > float(a[0]["val_bpb"]) > float(b[1]["val_bpb"])
            assert (key(a[4])[1:], key(b[4])[1:]) == (("8192", "512"), ("6144", "512"))
    fraction = 100 * mean(gaps[1]) / mean(gaps[6])
    assert round(fraction, 1) == 94.6
    print(
        f"Initial search: {fraction:.1f}% of the final gap at trial 1. All 21 common-score checkpoints tied."
    )


def rules(demo):
    queries = defaultdict(list)
    for q in read(OPT / "queries.csv"):
        if q["mode"] == "step" and q["arm"] in ("fixed", "evolve"):
            queries[q["seed"], q["arm"]].append(q)
    recorded = {
        (e["seed"], int(e["turn"])): e
        for e in read(OPT / "policy_events.csv")
        if e["arm"] == "evolve" and e["mode"] == "step"
    }
    assert len(recorded) == 90
    assert len(demo["choices"]) == 1000 and len(queries) == 20
    assert set(demo["search"]) == set(map(str, range(5120, 5130)))
    for seed, pair in demo["search"].items():
        domain = Domain(int(seed))
        assert set(pair) == {"fixed", "evolve"}
        for arm, items in pair.items():
            hist = []
            state = blank()
            assert len(items) == 20
            for t, (q, item) in enumerate(zip(queries[seed, arm], items, strict=True), 1):
                idx = int(q["index"])
                y = float(q["bpb"])
                assert t == int(q["turn"]) and item["k"] == idx
                assert y == item["score"] and float(q["best"]) == item["best"]
                assert (q["code"], q["if_better"], q["if_worse"], q["prediction"]) == tuple(
                    item[k] for k in ("choice", "yes", "no", "pred")
                )
                pool, effective = domain.routed(hist, state["active"])
                assert len(pool) == item["eligible"] and q["active"] == effective == item["route"]
                assert state["stage"] == item["active"]
                displayed = domain.task(arm, hist, state)["pool"]
                assert idx in displayed
                if t == 1:
                    assert not item["pool"] and len(displayed) == 1000
                else:
                    assert displayed == item["pool"]
                improved = bool(hist) and y < min(r["bpb"] for r in hist)
                assert item["up"] == improved
                hist.append(
                    {
                        "index": idx,
                        "code": q["code"],
                        "bpb": y,
                        "improved": improved,
                        "success": q["if_better"],
                        "failure": q["if_worse"],
                    }
                )
                state, event = transition(arm, int(seed), state, hist)
                assert item["inc"] == min(hist, key=lambda r: r["bpb"])["index"]
                assert item["next"] == state["active"]
                assert item["change"] == (event["action"] if event else None)
                if event:
                    row = recorded[seed, t]
                    assert (row["old"], row["new"], row["decision"], row["branch"]) == (
                        event["old"],
                        event["new"],
                        event["action"],
                        event.get("branch", ""),
                    )
        assert [(q["k"], q["score"]) for q in pair["fixed"][:2]] == [
            (q["k"], q["score"]) for q in pair["evolve"][:2]
        ]
    fixed = demo["search"]["5120"]["fixed"]
    ad = demo["search"]["5120"]["evolve"]
    assert [tuple(ad[i - 1][k] for k in ("route", "change", "next")) for i in [2, 4, 6, 8]] == [
        ("ANY", "trial", "COVER"),
        ("COVER", "promote", "COVER"),
        ("COVER", "trial", "LOCAL"),
        ("LOCAL", "rollback", "COVER"),
    ]
    assert not set(fixed[2]["pool"]).intersection(ad[2]["pool"])
    assert len(fixed[2]["pool"]) == len(ad[2]["pool"]) == 16
    assert ad[2]["eligible"] == 100 and ad[2]["up"] and not fixed[2]["up"]
    assert demo["choices"][ad[2]["k"]]["method"] == "muon_row"
    assert [round(ad[i - 1]["best"], 6) for i in [2, 3]] == [1.474344, 1.466365]
    assert not any(q["up"] for q in ad[6:8]) and ad[8]["route"] == "COVER"
    print("Rule selection: 400 decisions and 90 adaptive events replayed.")
    print(
        "  Search 5120: Q2 try coverage, Q3 overlap 0/16, Q4 retain coverage, Q6 try local, Q8 restore coverage."
    )


def programs(demo):
    table = json.loads((DOMAINS / "optimizer.json").read_bytes())["rows"]

    def families(indices):
        return {table[i]["x"][0] for i in indices}

    def rank(i):
        return 1 + sum(row["y"] < table[i]["y"] for row in table)

    for model in ["deepseek", "qwen"]:
        runs = {}
        for arm in ["fixed", "memory", "rsi"]:
            data = json.loads((SELF / "records" / model / f"{arm}.json").read_bytes())
            rows = runs[arm] = data["rows"]
            assert len(rows) == 20 and data["complete"]
            assert [r["t"] for r in rows] == list(range(1, 21))
            for r, shown in zip(rows, demo[model][arm], strict=True):
                assert {"t", "index", "x", "bpb", "best"} <= set(shown)
                if r["t"] >= 3:
                    assert {
                        "shortlist",
                        "initial_policy_shortlist",
                        "instruction",
                        "test",
                        "program",
                        "width",
                    } <= set(shown)
                assert all(r.get(k) == v for k, v in shown.items()), (model, arm, r["t"])
            for r in rows:
                src = table[r["index"]]
                assert r["x"] == src["x"] and r["bpb"] == src["y"]
        assert all(
            [r["index"] for r in run[:3]] == [r["index"] for r in runs["rsi"][:3]] for run in runs.values()
        )
        assert all(r["instruction"] == runs["fixed"][2]["instruction"] for r in runs["fixed"][2:])
        assert any(r["instruction"] != runs["memory"][2]["instruction"] for r in runs["memory"][3:])
        for arm in ("fixed", "memory"):
            assert all(
                (r["program"], r["width"]) == (runs[arm][2]["program"], runs[arm][2]["width"])
                for r in runs[arm][2:]
            )
        active = runs["rsi"]
        winners = [min(run, key=lambda r: r["bpb"]) for run in runs.values()]
        if model == "deepseek":
            assert all(
                families(r["shortlist"]) == {"adamw"} for arm in ("fixed", "memory") for r in runs[arm][2:]
            )
            assert all(families(r["shortlist"]) == {"adamw"} for r in active[2:4])
            q2, q5, q7 = active[1], active[4], active[6]
            assert "-3*count('optimizer')" in q5["program"].replace(" ", "")
            assert len(families(q5["shortlist"])) == 5 and families(q5["initial_policy_shortlist"]) == {
                "adamw"
            }
            assert all(r["x"][0] == "adamw" for r in active[:6])
            assert q7["x"] == ["muon_ns", "1.25", "short_decay"] and q7["x"][1:] == q2["x"][1:]
            assert q7["index"] not in q7["initial_policy_shortlist"]
            assert [round(r["bpb"], 6) for r in (q2, q7)] == [1.570574, 1.473285]
            assert [(r["t"], rank(r["index"])) for r in winners] == [(2, 810), (2, 810), (19, 23)]
            assert winners[-1]["x"][0] == "muon_row"
            print("DeepSeek: Q5 all five families eligible, Q7 first Muon selection, Q19 rank 23/1,000.")
        else:
            assert [r["t"] for r in winners] == [6, 8, 8] and len({r["index"] for r in winners}) == 1
            assert rank(winners[0]["index"]) == 26
            assert sum(a["program"] != b["program"] for a, b in itertools.pairwise(active[2:])) == 7
            print(
                "Qwen: seven formula changes. Frozen, text-only and editable programs select rank 26/1,000."
            )
    print("All 120 displayed program decisions match the recorded trajectories.")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    demo, edited = experiment_data()
    verify_replay()
    rules(demo)
    programs(edited)


if __name__ == "__main__":
    main()
