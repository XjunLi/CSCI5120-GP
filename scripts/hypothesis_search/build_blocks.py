"""Build two seed-42 architecture tables in original design order."""

import argparse
import csv
from hashlib import sha256
import io
import json
import math
import re
from pathlib import Path

if __package__:
    from .build_domains import ROOT, OUT, encode
else:
    from build_domains import ROOT, OUT, encode


REV = "33da9725f75c32bd3cad4928dbfb322141ada4be"
BASE = "results/blocks/runs/blocks-"
SMALL = ["kv_heads", "window_pattern", "mlp", "value_gate"]
WIDE = [*SMALL[:3], "expansion", SMALL[3]]


def read(path, sources):
    raw = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    sources[path] = sha256(raw).hexdigest()
    return raw


def validated(plan, path, axes, seeds, sources):
    raw = read(path, sources).decode("utf-8-sig")
    found, digests = {}, set()
    for row in csv.DictReader(io.StringIO(raw)):
        i, seed = int(row["index"]), int(row["seed"])
        if not 0 <= i < len(plan) or seed not in seeds or (seed, i) in found:
            raise ValueError(f"Invalid or duplicate index {seed}/{i}")
        if any(row[a] != str(plan[i][a]) for a in axes):
            raise ValueError(f"Plan mismatch at {seed}/{i}")
        score = float(row["bpb"])
        if (row.get("status", "ok") != "ok" or not math.isfinite(score) or score <= 0
                or int(row["steps"]) != 730 or int(row["tokens"]) != 23_920_640
                or not 0 < int(row["bytes"]) <= 16_000_000 or int(row["params"]) <= 0
                or not re.fullmatch("[0-9a-f]{64}", row["sha256"]) or row["sha256"] in digests):
            raise ValueError(f"Invalid training record at {seed}/{i}")
        found[seed, i] = row
        digests.add(row["sha256"])
    if len(found) != len(plan) * len(seeds):
        raise ValueError("Incomplete seed coverage")
    return [found[42, i] for i in range(len(plan))]


def make(domain, axes, description, records, sources, **extra):
    rows = [dict(x=[r[a] for a in axes], y=float(r["bpb"]), n=1) for r in records]
    if len({tuple(r["x"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate architecture")
    meta = dict(revision=REV, sha256_lf=sources, train_seeds=[42], runs=len(rows), steps=730,
                target_tokens=23_920_640, max_bytes=16_000_000, metric="development BPB", source_column="bpb",
                selection="Original design index order, seed 42 only.", **extra)
    return dict(domain=domain, axes=axes, description=description, budget=20, rows=rows, provenance=meta)


def build():
    sources = {}
    old = json.loads(read(BASE + "lookup/plan.json", sources))
    if len(old["design"]) != 72 or old["seeds"] != [42, 43, 44]:
        raise ValueError("Unexpected lookup design")
    small = validated(old["design"], BASE + "lookup/measurements.csv", SMALL, old["seeds"], sources)
    original = make("blocks72", SMALL,
                    "Choose KV head count, attention window pattern (S short, L long), MLP and value gate. "
                    "MLP expansion is fixed at 4.", small, sources.copy())
    plan = json.loads(read(BASE + "wide/plan.json", sources))
    if len(plan["configs"]) != 1080 or set(plan["reuse"].values()) != set(range(72)) or len(plan["reuse"]) != 72:
        raise ValueError("Unexpected wide design or reuse map")
    wide = validated(plan["configs"], BASE + "wide/ranking.csv", WIDE, (42,), sources)
    # Artifact accounting uses the training source bytes at REV, not the current implementation.
    archived = {
        "train.py": (3262, "142be7a734831bb8bca8fbe5a76d0f2111a6ff94a9f3e0d470959993a3e814ac"),
        "architecture.py": (3171, "cfbc87ccbe0e1a697c0178dd5e405c601d1a46d4bf9e1257151b30f6cc11b284"),
    }
    extra = 0
    for filename, (size, digest) in archived.items():
        if plan["code"][filename] != digest:
            raise ValueError(f"Unexpected training revision for {filename}")
        sources["scripts/blocks_wide/" + filename] = digest
        extra += size
    common = [*SMALL, "sha256", "bpb", "params", "steps", "tokens", "seconds", "seed"]
    for i, row in enumerate(wide):
        j = plan["reuse"].get(str(i))
        if j is None:
            if row["origin"] != "new":
                raise ValueError(f"Unexpected reused row at {i}")
            continue
        prev = small[j]
        if (plan["configs"][i] != old["design"][j] | {"expansion": 4}
                or row["origin"] != f"runs/blocks-lookup/raw/42-{j:02}.json"
                or any(row[k] != prev[k] for k in common)
                or int(row["bytes"]) != int(prev["bytes"]) + extra):
            raise ValueError(f"Invalid reuse from original index {j} to wide index {i}")
    expanded = make("blocks", WIDE,
                    "Choose KV head count, attention window pattern (S short, L long), MLP, hidden expansion "
                    "factor and value gate. Each model uses six layers and four query heads.", wide, sources,
                    new_runs=1008, reused_from_blocks72=72, extra_code_bytes=extra)
    return expanded, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for d in build():
        target = args.out / (d["domain"] + ".json")
        data = encode(d)
        if args.check:
            if target.read_bytes().replace(b"\r\n", b"\n") != data:
                raise ValueError(f"Stored table differs from sources: {target}")
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(d["domain"], len(d["rows"]), "cells,", d["budget"], "queries,", sha256(data).hexdigest())


if __name__ == "__main__":
    main()
