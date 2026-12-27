"""Read the completed development search and define a distinct, full factorial experiment."""
from itertools import product
import math
import random

from lab.protocol import (BYTE_LIMIT, PROFILES, REVISION, ROOT, ROUNDS, SEEDS,
                          allowed, baseline, digest, identity, read, source_hashes)
from research import ARMS, records_for


def config_for(seed_vocab_context, profile):
    _, vocab, context = seed_vocab_context
    return baseline(profile) | dict(vocab_size=vocab, context=context)


def job_name(job):
    return "s{}-v{}-c{}".format(*job)


def check_metrics(row, profile):
    spec = PROFILES[profile]
    size = row["artifact_bytes"]
    if (row["steps"] != spec["steps"] or row["tokens"] != spec["steps"] * spec["batch_tokens"]
            or not 0 < size == row["model_bytes"] + row["code_bytes"]
            or row["status"] != ("oversize" if size > BYTE_LIMIT else "ok")
            or not all(math.isfinite(row[k]) and row[k] > 0
                       for k in ("training_seconds", "elapsed_seconds", "parameters"))):
        raise ValueError("Training budget, size or timing mismatch")
    if row["status"] == "ok" and not (0 < row["val_bpb"] < math.inf):
        raise ValueError("Invalid development BPB")


def history_for(run, spec):
    base = read(run / "baseline.json")
    if (base["spec_id"] != identity(spec) or base["config"] != spec["baseline"]
            or base["round"] != 0 or base["status"] != "ok"):
        raise ValueError(f"Baseline mismatch in {run}")
    check_metrics(base, spec["profile"])
    result = {"baseline": base}
    for arm in ARMS:
        rows = records_for(run / arm, base)
        if len(rows) != ROUNDS:
            raise ValueError(f"Finish the first search: {run}/{arm}")
        best = base
        for row in rows:
            if row["status"] in ("ok", "oversize"):
                cfg = row["config"]
                if (any(cfg[k] not in vs for k, vs in spec["allowed"].items())
                        or cfg != spec["baseline"] | {k: cfg[k] for k in spec["allowed"]}):
                    raise ValueError("Original configuration outside the text track")
                check_metrics(row, spec["profile"])
            elif row["status"] not in ("invalid", "failed"):
                raise ValueError("Unknown original trial status")
            improved = row["status"] == "ok" and row["val_bpb"] < best["val_bpb"]
            if row["parent_round"] != best["round"] or row["kept"] != improved:
                raise ValueError(f"Unexpected first-search decision in {run}/{arm}")
            if improved:
                best = row
        # No free-form replies, paths, weights, or confirmation scores in the grid plan.
        result[arm] = [{k: row[k] for k in ("round", "status", "config", "val_bpb", "kept",
                                           "elapsed_seconds", "checksum") if k in row} for row in rows]
    return result


def verify_data(profile, data_id, vocabularies):
    """Check exactly the training and dev files used here, never open confirm.txt."""
    folder = ROOT / "data" / ("research-" + profile)
    data = read(folder / "manifest.json")
    if data["profile"] != profile or identity(data) != data_id:
        raise ValueError("Data manifest differs from first search")
    for name in ["dev.txt", "bpe.json", *(f"train-{v}.npy" for v in vocabularies)]:
        if digest((folder / name).read_bytes()) != data["files"][name]:
            raise ValueError(f"Data changed: {name}")
    return folder, data


def order_jobs(plan):
    seen = {(int(seed), r["config"]["vocab_size"], r["config"]["context"])
            for seed, history in plan["history"].items() for arm in ARMS
            for r in history[arm] if r["status"] == "ok"}
    b = plan["baseline"]
    jobs = [[s, b["vocab_size"], b["context"]] for s in plan["seeds"]]
    levels = list(product(plan["vocabularies"], plan["contexts"]))
    random.Random(5120).shuffle(levels)
    rest = [[s, v, c] for v, c in levels for s in plan["seeds"] if [s, v, c] not in jobs]
    # Ranking depends only on coverage, never on BPB. Keep adjacent seeds together.
    return jobs + sorted(rest, key=lambda job: tuple(job) in seen)


def make_plan(source, profile):
    previous = read(source / "plan.json")
    seeds = list(SEEDS) if profile == "team" else [42]
    hashes = source_hashes()
    if previous["profile"] != profile or previous["seeds"] != seeds or previous["sources"] != hashes:
        raise ValueError("Expected the original text search, seeds and unchanged controlled sources")
    fixed = PROFILES[profile]
    _, data = verify_data(profile, previous["data_id"], fixed["vocabularies"])
    history = {}
    env = None
    for seed in seeds:
        run = source / f"seed-{seed}"
        spec = read(run / "spec.json")
        if env is None:
            env = spec["environment"]
        expected = dict(profile=profile, track="text", seed=seed, agent=previous["agent"],
                        model=previous["model"], fixed=fixed, allowed=allowed("text", profile),
                        baseline=baseline(profile), byte_limit=BYTE_LIMIT, rounds=ROUNDS,
                        upstream=REVISION, sources=hashes, environment=env, data=data)
        if spec != expected:
            raise ValueError(f"Original experiment conditions differ in {run}")
        history[str(seed)] = history_for(run, spec)
    plan = dict(version=1, profile=profile, seeds=seeds, history=history, sources=hashes,
                environment=env, data_id=previous["data_id"], original_plan_id=identity(previous),
                original_agent=previous["agent"], original_model=previous["model"],
                baseline=baseline(profile), byte_limit=BYTE_LIMIT, **fixed)
    plan["jobs"] = order_jobs(plan)
    return plan


def checked_row(root, plan, job, verify_model=False):
    stem = root / "cells" / job_name(job)
    row = read(stem.with_suffix(".json"))
    checksum = row.pop("checksum")
    if (identity(row) != checksum or row["plan_id"] != identity(plan)
            or row["seed"] != job[0] or row["config"] != config_for(job, plan["profile"])):
        raise ValueError(f"Changed grid result: {stem}")
    check_metrics(row, plan["profile"])
    if verify_model and digest(stem.with_suffix(".ptz").read_bytes()) != row["model_sha256"]:
        raise ValueError(f"Changed grid weights: {stem}")
    return row


def completed(root, plan, verify_models=False):
    return [checked_row(root, plan, job, verify_models) for job in plan["jobs"]
            if (root / "cells" / (job_name(job) + ".json")).is_file()]
