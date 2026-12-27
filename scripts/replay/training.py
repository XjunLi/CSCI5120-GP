import json
from statistics import mean

from scripts.replay.common import BLK, GRID, OPT, RESULTS, ROOT, SEEDS, read


def pilot():
    base = RESULTS
    gaps = []
    changes = []
    for k in range(3):
        runs = []
        for variant in ("feedback", "nofeedback"):
            (log,) = (base / f"chatgpt_{variant}_seed{k}").glob("*.jsonl")
            records = [json.loads(x) for x in log.read_text(encoding="utf8").splitlines()]
            assert len(records) == 50
            runs.append(records)
        assert [q["architecture"] for q in runs[0][:10]] == [q["architecture"] for q in runs[1][:10]]
        a, b = [max(rows, key=lambda r: float(r["val_accuracy"])) for rows in runs]
        gaps.append(float(a["val_accuracy"]) - float(b["val_accuracy"]))
        changes.append(a["architecture"] != b["architecture"])
    assert sum(changes) == 1 and round(mean(gaps), 3) == 0.018
    print(f"NAS pilot: 3 paired starts, 1 change in winner, mean gain {mean(gaps):.6f} percentage points.")


def six_trials(title, rows, fixed, adaptive, wins):
    def best(seed, agent):
        trials = [
            row
            for row in rows
            if row["seed"] == seed
            and row.get("experiment", "search") == "search"
            and row["arm"] in (agent, "baseline", "shared")
        ]
        assert sorted(int(r["round"]) for r in trials) == list(range(7))
        return min(float(r.get("dev_bpb") or r["val_bpb"]) for r in trials)

    a, b = ([best(s, arm) for s in SEEDS] for arm in ("fixed", "adaptive"))
    assert (round(mean(a), 6), round(mean(b), 6), sum(x > y for x, y in zip(a, b))) == (
        fixed,
        adaptive,
        wins,
    ), title
    print(
        f"  {title}: fixed {mean(a):.6f}, adaptive {mean(b):.6f}, gain {mean(a) - mean(b):+.6f}, wins {wins}/3"
    )


def depth_ablation(rows, first, second, expected):
    by_key = {(r["config"], r["seed"]): r for r in rows if r["experiment"] == "ablation"}
    gains = []
    for seed in SEEDS:
        a, b = (by_key[c, seed] for c in (first, second))
        assert int(a["effective_depth"]) == int(b["effective_depth"]) == 8
        gains.append(float(a["dev_bpb"]) - float(b["dev_bpb"]))
        if first == "8x1":
            assert round(100 * (1 - int(b["parameters"]) / int(a["parameters"])), 2) == 35.19
        else:
            assert int(a["parameters"]) == int(b["parameters"]) == 11_272_336
    assert round(mean(gains), 6) == expected, (first, second, gains)
    print(f"  {first} minus {second}: {mean(gains):+.6f} BPB")


def training():
    depth, sharing = (
        read(ROOT / "docs/depth/tables" / name / "development_runs.csv") for name in ("depth", "depth_plus")
    )
    text = read(RESULTS / "text/paired_search/trials-42-44.csv")
    grid = read(RESULTS / "text/tokenizer_context_grid/trials.csv")
    optimizer = read(OPT / "measurements.csv")
    blocks = (
        read(BLK / "blocks-study/all_valid.csv")
        + read(GRID / "measurements.csv")
        + read(BLK / "blocks-wide/ranking.csv")
    )
    blocks = {r.get("model_sha256") or r["sha256"]: r for r in blocks}
    studies = (depth, sharing, text, grid, blocks.values(), optimizer)
    assert [len(x) for x in studies] == [51, 66, 39, 60, 1238, 1000]
    runs = tokens = 0
    for rows in studies:
        for r in rows:
            assert r.get("status", "ok") == "ok"
            assert int(r["steps"]) == 730 and int(r["tokens"]) == 23_920_640
            assert 0 < int(r.get("artifact_bytes") or r["bytes"]) <= 16_000_000
            runs += 1
            tokens += int(r["tokens"])
    assert (runs, tokens) == (2454, 58_701_250_560)
    print(f"Training measurements: {runs:,} runs, {tokens:,} targets.")
    six_trials("Depth", depth, 1.452040, 1.449470, 2)
    six_trials("Sharing", sharing, 1.451191, 1.450182, 1)
    six_trials("Vocabulary", text, 1.475353, 1.472828, 3)
    depth_ablation(depth, "8x1", "4x2", 0.002351)
    depth_ablation(sharing, "4x2-AM", "4x2-AV", 0.020673)
    scores = {(r["seed"], r["vocab_size"], r["context"]): float(r["val_bpb"]) for r in grid}
    for vocab, expected in [("4096", -0.005074), ("6144", 0.007292)]:
        change = [scores[s, vocab, "512"] - scores[s, vocab, "1024"] for s in SEEDS]
        assert round(mean(change), 6) == expected and all(x * expected > 0 for x in change)
        print(f"  Context 512 minus 1024 at vocabulary {vocab}: {mean(change):+.6f} BPB")
