"""Check the public development tables and reproduce paired estimates without GPUs."""

import argparse
import csv
import hashlib
from itertools import combinations, product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "docs/depth/tables"
SUMS = ROOT / "results/depth/SHA256SUMS"
SEEDS = ("42", "43", "44")
FLAGS = ("share_attention", "share_mlp", "share_values")
ARMS = ("fixed", "adaptive")


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_table(folder, name, rows, write):
    if write:
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        expected = read(folder, name)
        for old, new in zip(expected, rows, strict=True):
            assert old.keys() == new.keys()
            for k, v in new.items():
                if isinstance(v, float):
                    assert isclose(float(old[k]), v, abs_tol=1e-12, rel_tol=1e-12), (name, k)
                else:
                    assert old[k] == str(v), (name, k)


def score(row):
    return float(row["dev_bpb"])


def validate(row, plus):
    assert row["seed"] in SEEDS and row["status"] == "ok" and 0 < score(row) < float("inf")
    assert int(row["steps"]) == 730 and int(row["tokens"]) == 730 * 32768
    size = int(row["model_bytes"]) + int(row["code_bytes"])
    assert size == int(row["artifact_bytes"]) <= 16_000_000
    assert isfinite(float(row["training_seconds"])) and float(row["training_seconds"]) > 0
    u, r = int(row["unique_layers"]), int(row["repeats"])
    d = u * r
    assert d == int(row["effective_depth"]) and u in range(2, 13, 2) and r in (1, 2, 3)
    flags = [row.get(k, "True") for k in FLAGS]
    assert all(v in ("True", "False") for v in flags)
    a, m, v = [u if flag == "True" else d for flag in flags]
    assert int(row["parameters"]) == 4194304 + 2 * d + 196640 * a + 524288 * (m + v)
    label = f"{u}x{r}"
    if plus:
        ties = "".join(c for c, f in zip("AMV", flags) if f == "True")
        assert ties and row["layout"] in ("pairs", "stack")
        if r == 1:
            assert ties == "AMV" and row["layout"] == "stack"
        label += "-" + (ties if r > 1 else "none")
        if row["layout"] == "pairs":
            assert u > 2
            label += "-pairs"
    assert label == row["config"]


def search(records, trajectory, plus):
    raw = {(r["seed"], r["arm"], int(r["round"])): r for r in records if r["experiment"] == "search"}
    assert len(raw) == 39 and len(trajectory) == 42
    fields = ["unique_layers", "repeats"] + ([*FLAGS, "layout"] if plus else [])
    pairs = []
    for seed in SEEDS:
        base = raw[seed, "shared", 0]
        assert base["config"] == ("4x2-AMV" if plus else "6x1")
        pair = dict(seed=seed, baseline=score(base))
        for arm in ARMS:
            path = [x for x in trajectory if x["seed"] == seed and x["arm"] == arm]
            assert [int(x["round"]) for x in path] == list(range(7))
            best, seen, route = base, {base["config"]}, "open"
            for n, step in enumerate(path):
                row = raw[seed, arm, n] if n else base
                assert (row["config"], score(row)) == (step["config"], score(step))
                if n:
                    assert step["parent_round"] == best["round"] and row["config"] not in seen
                    assert [k for k in fields if row[k] != best[k]] == [step["change"]]
                    seen.add(row["config"])
                    keep = score(row) < score(best)
                    assert step["kept"] == row["kept"] == str(keep)
                    assert step["route"] == route
                    if keep:
                        best = row
                    decision = ""
                    if arm == "adaptive":
                        if n == 2:
                            route = step["if_kept" if keep else "if_rejected"]
                            decision = "try"
                        if n == 4:
                            gained = any(x["kept"] == "True" for x in path[3:5])
                            decision = "promote" if gained else "rollback"
                            if not gained:
                                route = "open"
                        if n >= 3:
                            assert 0 < int(step["allowed_choices"]) <= int(step["open_choices"])
                    assert step["next_route"] == route and step["decision"] == decision
                assert step["incumbent"] == best["config"] and float(step["best_bpb"]) == score(best)
            pair[arm] = score(best)
            pair[arm + "_config"] = best["config"]
            pair[arm + "_round"] = best["round"]
        pair["fixed_minus_adaptive"] = pair["fixed"] - pair["adaptive"]
        pairs.append(pair)
    return pairs


def ablations(records, plus):
    cases = (
        ["AMV", "AM", "AV", "A", "MV", "M", "V", "none", "AMV-pairs"]
        if plus
        else ["4x1", "4x2", "4x3", "8x1"]
    )
    by_case = {
        (r["arm"] if plus else r["config"], r["seed"]): r
        for r in records
        if r["experiment"] == "ablation"
    }
    assert len(by_case) == len(cases) * 3
    groups, diffs = [], []
    for key in cases:
        rows = [by_case[key, seed] for seed in SEEDS]
        if plus:
            expected = "8x1-none" if key == "none" else "4x2-" + key
            assert all(r["config"] == expected for r in rows)
        values = list(map(score, rows))
        groups.append(
            dict(
                case=key,
                parameters=int(rows[0]["parameters"]),
                **{"seed" + s: v for s, v in zip(SEEDS, values)},
                mean_bpb=mean(values),
                sample_sd=stdev(values),
                mean_bytes=mean(int(r["artifact_bytes"]) for r in rows),
                mean_seconds=mean(float(r["training_seconds"]) for r in rows),
                mean_peak_mib=mean(float(r["peak_vram_mib"]) for r in rows),
            )
        )

    def add(label, vals):
        diffs.append(
            dict(
                contrast=label,
                **{"seed" + s: v for s, v in zip(SEEDS, vals)},
                mean=mean(vals),
                sample_sd=stdev(vals),
                positive=sum(v > 0 for v in vals),
            )
        )

    pairs = (
        [("AM", "AV"), ("AMV", "AMV-pairs"), ("M", "V"), ("none", "AMV"), ("none", "V"), ("AV", "V")]
        if plus
        else [("4x1", "4x2"), ("8x1", "4x2"), ("4x2", "4x3"), ("4x1", "8x1")]
    )
    for left, right in pairs:
        add(left + " - " + right, [score(by_case[left, s]) - score(by_case[right, s]) for s in SEEDS])
    if plus:
        for i, letter in enumerate("AMV"):
            backgrounds = list(product((False, True), repeat=2))

            def case(flags, share):
                mask = flags[:i] + (share,) + flags[i:]
                return "".join(k for k, use in zip("AMV", mask) if use) or "none"

            add(
                letter + " shared - independent",
                [
                    mean(
                        score(by_case[case(f, True), s]) - score(by_case[case(f, False), s])
                        for f in backgrounds
                    )
                    for s in SEEDS
                ],
            )
    return groups, diffs


def analyze(track, write):
    folder, plus = TABLES / track, track == "depth_plus"
    records = read(folder, "development_runs")
    assert len(records) == (66 if plus else 51)
    for row in records:
        validate(row, plus)
    pairs = search(records, read(folder, "trajectory"), plus)
    groups, diffs = ablations(records, plus)
    repeats = [
        dict(
            seed=a["seed"],
            config=a["config"],
            arm1=a["arm"],
            round1=a["round"],
            arm2=b["arm"],
            round2=b["round"],
            abs_difference=abs(score(a) - score(b)),
        )
        for a, b in combinations(records, 2)
        if a["seed"] == b["seed"] and a["config"] == b["config"]
    ]
    for name, data in (
        ("architectures", groups),
        ("contrasts", diffs),
        ("search_pairs", pairs),
        ("repeatability", repeats),
    ):
        check_table(folder, name, data, write)
    ds = [p["fixed_minus_adaptive"] for p in pairs]
    hours = sum(float(r["training_seconds"]) for r in records) / 3600
    print(
        f"{track} | {len(records)} runs | {hours:.4f} training hours | "
        f"fixed - adaptive {mean(ds):+.6f} (SD {stdev(ds):.6f})"
    )
    print(
        f"  {len(repeats)} repeat pairs | median gap {median(r['abs_difference'] for r in repeats):.6f}"
    )
    for diff in diffs:
        print(f"  {diff['contrast']} {diff['mean']:+.6f} (SD {diff['sample_sd']:.6f})")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Replace derived CSVs and data checksums")
    rebuild = parser.parse_args().rebuild
    for track in ("depth", "depth_plus"):
        analyze(track, rebuild)
    checks = "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.relative_to(ROOT).as_posix() + "\n"
        for f in sorted(TABLES.glob("*/*.csv"))
    )
    if rebuild:
        SUMS.write_text(checks, encoding="utf-8", newline="\n")
    else:
        assert checks == SUMS.read_text(encoding="utf-8"), "Public data checksums differ"
        print("Verified all 117 development records, both trajectories per seed and all CSVs.")
