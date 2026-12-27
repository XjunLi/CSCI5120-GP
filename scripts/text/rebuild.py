"""Rebuild summary tables from development records without loading any model."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.protocol import (BYTE_LIMIT, PROFILES, REVISION, ROOT, ROUNDS, SEEDS, allowed,
                          baseline, identity, read, write)
from lab.harness import brief, candidate, update_policy
from research import ARMS, records_for, summary
from text_lab import grid_plan, grid_report, grid_search, report


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def rebuild(src, out):
    pair = out / "paired_search"
    grid = out / "tokenizer_context_grid"
    pair.mkdir(parents=True, exist_ok=True)
    grid.mkdir(parents=True, exist_ok=True)
    table = []
    detailed = []
    metadata = read(src / "protocol.json")
    # These trials used the archived trainer; later commits include additional tracks.
    require(identity(metadata["sources"]) == "fa9d671f0f48faf2a027b947f586d2eed1d5a46ae1020b6e161385d5bbd15d28",
            "Source hashes differ from the original text trainer")
    plan = dict(profile="team", seeds=list(SEEDS), baseline=baseline("team"), history={}, **PROFILES["team"])
    for seed in SEEDS:
        folder = src / "paired_search" / "records" / f"text-{seed}"
        spec = read(folder / "spec.json")
        base = read(folder / "baseline.json")
        require(spec["track"] == "text" and spec["profile"] == "team" and spec["seed"] == seed
                and spec["allowed"] == allowed("text", "team") and spec["baseline"] == plan["baseline"]
                and spec["rounds"] == ROUNDS and spec["byte_limit"] == BYTE_LIMIT and spec["upstream"] == REVISION
                and spec["fixed"] == PROFILES["team"] and spec["sources"] == metadata["sources"]
                and spec["environment"] == metadata["environment"] and spec["model"] == metadata["model"]
                and spec["agent"] == metadata["agent"] and identity(spec["data"]) == metadata["data_id"]
                and read(folder / "input.json") == metadata["input"], f"Protocol mismatch for seed {seed}")
        plan["history"][str(seed)] = grid_plan.history_for(folder, spec)
        for arm in ARMS:
            trials = records_for(folder / arm, base)
            for i, trial in enumerate(trials):
                state = brief(spec, base, trials[:i])
                require(trial["policy"] == state["policy"] and
                        trial["next_policy"] == update_policy(state["policy"], trials[:i+1], arm),
                        f"Bad policy transition {seed}/{arm}/{i+1}")
                if trial.get("config"):
                    require(candidate(trial["proposal"], state) == trial["config"], "Unexpected proposal")
            records = report.trajectory(spec, base, arm, trials)
            detailed.extend(records if arm == "fixed" else records[1:])
        item = summary(folder, spec, None, base, False)
        write(pair / f"summary-{seed}.json", item)
        table.append([seed, base["val_bpb"], item["fixed"]["val_bpb"], item["adaptive"]["val_bpb"],
                      item["dev_fixed_minus_adaptive"]])
    save_csv(pair / "dev-42-44.csv", ["seed", "baseline", "fixed", "adaptive", "fixed_minus_adaptive"], table)
    save_csv(pair / "trials-42-44.csv", report.FIELDS,
             ([report.csv_value(row[k]) for k in report.FIELDS] for row in detailed))

    raw = src / "tokenizer_context_grid" / "measurements.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    expected = {tuple(job) for job in grid_plan.order_jobs(plan)}
    for row in rows:
        job = row["seed"], row["config"]["vocab_size"], row["config"]["context"]
        require(job in expected and row["config"] == grid_plan.config_for(job, "team"), f"Unexpected {job}")
        expected.remove(job)
        grid_plan.check_metrics(row, "team")
    require(not expected, "Missing grid cells")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        grid_search.generate(tmp, plan, rows)
        grid_report.generate(tmp, plan, rows)
        for path in (tmp / "report").glob("*.csv"):
            (grid / path.name).write_text(path.read_text(encoding="utf-8-sig"), encoding="utf-8")
    scores = {(r["seed"], r["config"]["vocab_size"], r["config"]["context"]): r["val_bpb"]
              for r in rows if r["status"] == "ok"}
    require(len(scores) == 60, "Cannot rank an incomplete grid")
    reference = mean(scores[s, 8192, 1024] for s in SEEDS)
    cells = []
    for v in plan["vocabularies"]:
        for c in plan["contexts"]:
            values = [scores[s, v, c] for s in SEEDS]
            cells.append([v, c, *values, mean(values), stdev(values), reference-mean(values)])
    save_csv(grid / "grid.csv", ["vocab_size", "context", "seed42", "seed43", "seed44",
                                 "mean_bpb", "sample_sd", "baseline_minus_mean"], sorted(cells, key=lambda x: x[5]))


    # Treat the observed proposal sequence as fixed. No hypothetical agent calls.
    coverage = []
    for seed in SEEDS:
        baseline_cfg = (8192, 1024)
        for arm in ARMS:
            trace = [r for r in detailed if r["seed"] == seed and r["arm"] in ("baseline", arm)]
            best = scores[seed, *baseline_cfg]
            for r in trace:
                score = scores.get((seed, r["vocab_size"], r["context"])) if r["status"] == "ok" else None
                if score is not None:
                    best = min(best, score)
                coverage.append([seed, arm, r["round"], r["vocab_size"], r["context"],
                                 r["best_bpb"], score, best])
    save_csv(pair / "common-scores.csv", ["seed", "arm", "round", "vocab_size", "context",
                                        "original_best_bpb", "common_bpb", "common_best_bpb"], coverage)

    # Leave out one training seed only. The development text is still shared.
    selected = []
    for seed in SEEDS:
        others = [s for s in SEEDS if s != seed]
        v, c = min(((v, c) for v in plan["vocabularies"] for c in plan["contexts"]),
                   key=lambda x: mean(scores[s, *x] for s in others))
        bpb = scores[seed, v, c]
        ref = scores[seed, 8192, 1024]
        selected.append([seed, v, c, bpb, ref, bpb-ref])
    save_csv(grid / "held_seed.csv", ["held_seed", "vocab_size", "context", "held_bpb", "baseline_bpb",
                                    "winner_minus_baseline"], selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/text")
    parser.add_argument("--out", type=Path, help="Write to another directory instead of checking saved tables")
    args = parser.parse_args()
    if args.out:
        rebuild(args.source, args.out)
    else:
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            rebuild(args.source, tmp)
            for path in tmp.rglob("*"):
                if path.is_file():
                    name = path.relative_to(tmp)
                    require(path.read_text() == (args.source / name).read_text(), f"Mismatch: {name}")
            print("Verified paired records, grid coverage, budgets and regenerated tables.")
