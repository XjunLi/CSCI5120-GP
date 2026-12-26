"""Build evaluator tables from pinned development runs. Fetch the team branches first."""

import argparse
import csv
from hashlib import sha256
import io
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
import subprocess


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "hypothesis_domains"
REVISIONS = {
    "optimizer": "b3882a3ea1feaa29fe4e6fcd4fa2e6af833f3899",
    "schedule": "682db6efef16537a1cfef7c241d17da546f8c476",
    "text": "f8f65e97287eda87513cba58023f04ad4f1475b3",
    "depth": "ff98b6a028fab81231b9d750d87fbdea23861a79",
}
SEEDS = (42, 43, 44)


def read(domain, path, sources):
    ref = REVISIONS[domain] + ":" + path
    data = subprocess.check_output(["git", "show", ref], cwd=ROOT).replace(b"\r\n", b"\n")
    sources[path] = sha256(data).hexdigest()
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def depth_key(r):
    if int(r["effective_depth"]) != 8:
        raise ValueError("Unexpected depth")
    layers = (int(r["unique_layers"]), int(r["repeats"]))
    if layers not in {(4, 2), (8, 1)}:
        raise ValueError("Unexpected depth or repeats")
    # The 8x1 control has true flags in the source, but no parameter is reused.
    flags = [r["share_" + field] for field in ("attention", "mlp", "values")]
    if not set(flags) <= {"True", "False"}:
        raise ValueError("Invalid sharing flag")
    switches = tuple("shared" if layers[1] == 2 and f == "True" else "separate" for f in flags)
    return (*switches, r["layout"])


def collect(records, key, metric, seeds):
    groups = {}
    for r in records:
        x, seed, score = key(r), int(r["seed"]), float(r[metric])
        group = groups.setdefault(x, {})
        if seed in group:
            raise ValueError(f"Duplicate measurement for {x} and seed {seed}")
        if (r["status"] != "ok" or not math.isfinite(score) or score <= 0
                or int(r["steps"]) != 730 or int(r["tokens"]) != 23_920_640
                or not 0 < int(r.get("artifact_bytes", r.get("bytes"))) <= 16_000_000):
            raise ValueError(f"Invalid training run for {x} and seed {seed}")
        group[seed] = score
    for x, scores in groups.items():
        if set(scores) != set(seeds):
            raise ValueError(f"Incomplete or inconsistent seeds for {x}")
    return groups


def verify_means(groups, summary, key):
    seen = set()
    for r in summary:
        x = key(r)
        if x in seen or x not in groups:
            raise ValueError(f"Unexpected summary row {x}")
        scores = groups[x]
        if any(float(r[f"seed{seed}"]) != score for seed, score in scores.items()):
            raise ValueError(f"Seed scores disagree for {x}")
        if abs(mean(scores.values()) - float(r["mean_bpb"])) > 1e-12:
            raise ValueError(f"Summary mean disagrees for {x}")
        seen.add(x)
    if seen != groups.keys():
        raise ValueError("Summary does not cover the full grid")


def table(domain, axes, description, groups, metric, sources, selection):
    # Original optimizer indices are used for replay. Each other order depends only on inputs.
    keys = list(groups) if domain == "optimizer" else sorted(groups)
    rows = [dict(x=list(x), y=mean(groups[x].values()), n=len(groups[x])) for x in keys]
    provenance = dict(revision=REVISIONS[domain], sha256_lf=sources, selection=selection,
                      train_seeds=sorted(groups[keys[0]]), runs=sum(row["n"] for row in rows),
                      steps=730, target_tokens=23_920_640, max_bytes=16_000_000,
                      metric="development BPB", source_column=metric, reduction="arithmetic mean over training seeds")
    return dict(domain=domain, axes=axes, description=description, budget=min(20, len(rows) // 2),
                rows=rows, provenance=provenance)


def optimizer():
    sources = {}
    design = read("optimizer", "results/optimizer_harness/design.csv", sources)
    records = read("optimizer", "results/optimizer_harness/measurements.csv", sources)
    if len({r["id"] for r in records}) != 1000 or len({r["model_sha256"] for r in records}) != 1000:
        raise ValueError("Expected 1000 distinct configurations and trained models")
    for i, (plan, row) in enumerate(zip(design, records, strict=True)):
        if int(plan["index"]) != i or any(row[k] != v for k, v in plan.items()):
            raise ValueError(f"Measurement differs from design at index {i}")
    groups = collect(records, lambda r: (r["optimizer"], r["matrix_lr_scale"], r["recipe"]), "val_bpb", (42,))
    if len(groups) != 1000 or [len(set(x)) for x in zip(*groups)] != [5, 8, 25]:
        raise ValueError("Expected the complete 5 by 8 by 25 optimizer grid")
    return table("optimizer", ["optimizer", "lr_scale", "recipe"],
                 "Choose the matrix optimizer, learning rate multiplier and training recipe. "
                 "Base rates are 0.001 for AdamW and 0.04 for Muon variants, with AdamW for auxiliary weights.",
                 groups, "val_bpb", sources, "Full optimizer grid in original design index order.")


def text():
    sources = {}
    base = "results/text/tokenizer_context_grid/"

    def key(r):
        return r["vocab_size"], r["context"]

    groups = collect(read("text", base + "trials.csv", sources), key, "val_bpb", SEEDS)
    expected = product(("2048", "3072", "4096", "6144", "8192"), ("256", "512", "1024", "2048"))
    if set(groups) != set(expected):
        raise ValueError("Unexpected vocabulary or context grid")
    verify_means(groups, read("text", base + "grid.csv", sources), key)
    return table("text", ["vocab_size", "context"],
                 "Choose a BPE vocabulary size and training context in tokens. "
                 "Evaluation uses at most 1024 tokens per block.",
                 groups, "val_bpb", sources, "Complete independent tokenizer and context grid.")


def schedule():
    sources = {}
    base = "results/optimizer/beyond_optimizers/"

    def key(r):
        return r["optimizer"], r["lr"], r["warmdown"]

    groups = collect(read("schedule", base + "trials.csv", sources), key, "bpb", SEEDS)
    methods = {"adamw", "lion", "soap", "muon_pe", "normuon", "enhanced"}
    if {x[0] for x in groups} != methods:
        raise ValueError("Unexpected set of matrix optimizers")
    for method in methods:
        cells = {(r, w) for m, r, w in groups if m == method}
        rates = {r for r, _ in cells}
        if len(rates) != 5 or cells != set(product(rates, ("0.25", "0.5", "0.75"))):
            raise ValueError(f"Incomplete schedule grid for {method}")
    verify_means(groups, read("schedule", base + "grid.csv", sources), key)
    return table("schedule", ["optimizer", "lr", "warmdown"],
                 "Choose a matrix optimizer, a method-specific absolute learning rate and the final fraction "
                 "of steps with learning rate decay. Enhanced Muon adds cautious weight decay to NorMuon.",
                 groups, "bpb", sources, "Complete six-method ablation, excluding the earlier Muon pilot grid.")


def depth():
    sources = {}
    base = "docs/depth/tables/depth_plus/"
    records = [r for r in read("depth", base + "development_runs.csv", sources) if r["experiment"] == "ablation"]
    groups = collect(records, depth_key, "dev_bpb", SEEDS)
    expected = set(product(("shared", "separate"), repeat=3))
    if set(groups) != {(*x, "stack") for x in expected} | {("shared", "shared", "shared", "pairs")}:
        raise ValueError("Expected eight sharing options and one paired layout")
    by_case = {r["arm"]: depth_key(r) for r in records}
    verify_means(groups, read("depth", base + "architectures.csv", sources), lambda r: by_case[r["case"]])
    return table("depth", ["attention", "mlp", "value", "layout"],
                 "At eight block applications, choose whether attention with gates, MLPs and value embeddings "
                 "share weights. Shared modules follow ABCDABCD (stack) or ABABCDCD (pairs).",
                 groups, "dev_bpb", sources,
                 "Independent depth_plus controls only. The 8x1 control has no sharing, even with true flags.")


def encode(data):
    head = {k: v for k, v in data.items() if k != "rows"}
    body = ",\n".join("    " + json.dumps(row, allow_nan=False) for row in data["rows"])
    return (json.dumps(head, indent=2)[:-2] + ',\n  "rows": [\n' + body + "\n  ]\n}\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tables = [fn() for fn in (optimizer, schedule, text, depth)]
    for data in tables:
        dest = OUT / (data["domain"] + ".json")
        raw = encode(data)
        if args.check:
            if dest.read_bytes().replace(b"\r\n", b"\n") != raw:
                raise ValueError(f"Stored table differs from sources: {dest}")
        else:
            OUT.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(raw)
        print(data["domain"], len(data["rows"]), "cells,", data["budget"], "queries,", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
