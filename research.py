import argparse
import contextlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from filelock import FileLock, Timeout

from lab.corpus import corpus, prepare
from lab.harness import brief, candidate, incumbent, update_policy
from lab.protocol import (BYTE_LIMIT, PROFILES, REVISION, ROOT, ROUNDS, SEEDS, TRACKS,
                          allowed, baseline, digest, identity, read, source_hashes, training_config, write)
from lab.settings import TRAINING_TRACKS, track_name


ARMS = ("fixed", "adaptive")


def environment(profile):
    import torch
    from lab.trainer import training_device

    device = training_device(profile)
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name() if device.type == "cuda"
            else platform.processor() or platform.machine(),
            "packages": {name: version(name) for name in ("numpy", "tiktoken", "rustbpe", "pyarrow")}}


def experiment(profile, track, seed, agent, model):
    data, manifest = corpus(profile)
    spec = dict(profile=profile, track=track, seed=seed, agent=agent, model=model,
                fixed=PROFILES[profile], allowed=allowed(track, profile), baseline=baseline(profile, track),
                byte_limit=BYTE_LIMIT, rounds=ROUNDS, upstream=REVISION, sources=source_hashes(),
                environment=environment(profile), data=manifest)
    return spec, data


def load_run(root):
    stored = read(root / "spec.json")
    spec, data = experiment(**{key: stored[key] for key in ("profile", "track", "seed", "agent", "model")})
    if spec != stored:
        raise ValueError("Changed experiment, software, hardware, code or data. Start a fresh run.")
    base = read(root / "baseline.json")
    if base["spec_id"] != identity(spec) or base["status"] != "ok" or base["config"] != spec["baseline"]:
        raise ValueError("Baseline missing or inconsistent")
    if digest((root / "baseline.ptz").read_bytes()) != base["model_sha256"]:
        raise ValueError("Baseline artifact changed")
    return spec, data, base


def measured(config, spec, data, artifact):
    from lab.trainer import train

    start = time.monotonic()
    with contextlib.redirect_stdout(sys.stderr):
        result = train(config, spec["profile"], data, spec["seed"], artifact)
    result["elapsed_seconds"] = time.monotonic() - start
    return result


def initialize(args):
    spec, data = experiment(args.profile, args.track, args.seed, args.agent, args.model)
    path = args.run / "spec.json"
    if path.exists() and read(path) != spec:
        raise ValueError("Directory belongs to another experiment")
    if not path.exists():
        if any(f.name != ".lock" for f in args.run.iterdir()):
            raise ValueError("Use an empty experiment directory")
        write(path, spec)
    for arm in ARMS:
        (args.run / arm).mkdir(exist_ok=True)
    if not (args.run / "baseline.json").exists():
        result = measured(spec["baseline"], spec, data, args.run / "baseline.ptz")
        if result["status"] != "ok":
            raise ValueError(f"Baseline is infeasible: {result['status']}")
        write(args.run / "baseline.json", dict(result, round=0, spec_id=identity(spec), config=spec["baseline"]))
    return load_run(args.run)[2]


def records_for(folder, base):
    records = []
    previous = identity(base)
    for n, path in enumerate(sorted(folder.glob("trial-*.json")), 1):
        row = read(path)
        checksum = row.pop("checksum")
        if (path.name != f"trial-{n:02}.json" or row["round"] != n or row["arm"] != folder.name
                or row["previous"] != previous or checksum != identity(row)):
            raise ValueError(f"Inconsistent trial record: {path}")
        previous = checksum
        records.append(dict(row, checksum=checksum))
    return records


def prompt(state):
    rules = (ROOT / "program.md").read_text(encoding="utf-8")
    return rules + "\n\n" + json.dumps(state, ensure_ascii=False, allow_nan=False)


def one_proposal(command, state):
    with tempfile.TemporaryDirectory(prefix="research-agent-") as cwd:
        result = subprocess.run(command, input=prompt(state), encoding="utf-8", capture_output=True,
                                timeout=180, cwd=cwd, check=False)
    if result.returncode:
        raise ValueError(f"Agent exited with code {result.returncode}. Check CLI version, endpoint and model.")
    return result.stdout


def unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def record_trial(folder, spec, data, base, previous, raw, agent_seconds=None):
    state = brief(spec, base, previous)
    n = state["round"]
    row = dict(round=n, arm=folder.name, previous=previous[-1]["checksum"] if previous else identity(base),
               parent_round=state["parent_round"], policy=state["policy"], kept=False,
               prompt_sha256=digest(prompt(state).encode()), reply_sha256=digest(raw.encode()),
               agent_seconds=agent_seconds)
    try:
        if len(raw.encode()) > 16384:
            raise ValueError("Response exceeds 16 KiB")
        proposal = json.loads(raw, object_pairs_hook=unique_fields)
        config = candidate(proposal, state)
    except ValueError as e:
        row.update(status="invalid", reason=str(e))
    else:
        row.update(proposal=proposal, config=config)
        try:
            result = measured(config, spec, data, folder / f"trial-{n:02}.ptz")
        except (FloatingPointError, RuntimeError, MemoryError) as e:
            result = {"status": "failed", "reason": f"{type(e).__name__}: {str(e)[:240]}"}
        row.update(result)
        row["kept"] = row["status"] == "ok" and row["val_bpb"] < state["incumbent_bpb"]
    row["next_policy"] = update_policy(state["policy"], previous + [row], folder.name)
    row["checksum"] = identity(row)
    write(folder / f"trial-{n:02}.json", row)
    return row


def advance(args, spec, data, base):
    folder = args.run / args.arm
    records = records_for(folder, base)
    pending = folder / "pending.json"
    if pending.exists() and read(pending)["round"] <= len(records):
        pending.unlink()
    if args.action == "brief":
        print(prompt(brief(spec, base, records)))
        return
    if args.action != "loop" and len(records) == ROUNDS:
        raise ValueError("Search budget exhausted")
    if pending.exists() and args.action != "resume":
        raise ValueError("Interrupted measurement. Use resume with this same run and arm.")
    if args.action == "loop":
        command = args.command
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            raise ValueError("Pass the proposing CLI and its arguments after --")
    if args.action in ("step", "loop"):
        mode_path = args.run / "input.json"
        mode = {"mode": args.action}
        if args.action == "loop":
            mode["command_sha256"] = identity(command)
        if mode_path.exists() and read(mode_path) != mode:
            raise ValueError("Input mode and agent command must match across both arms")
        if not mode_path.exists():
            write(mode_path, mode)
    while len(records) < ROUNDS:
        state = brief(spec, base, records)
        if pending.exists():
            request = read(pending)
            if request["round"] != state["round"] or request["state"] != identity(state):
                raise ValueError("Pending trial belongs to a different history")
        else:
            if args.action == "resume":
                raise ValueError("No interrupted measurement")
            start = time.monotonic()
            if args.action == "loop":
                raw = one_proposal(command, state)
                if source_hashes() != spec["sources"] or read(args.run / "spec.json") != spec:
                    raise ValueError("Agent changed controlled files")
            else:
                raw = args.proposal.read_text(encoding="utf-8-sig")
            request = {"round": state["round"], "state": identity(state), "raw": raw,
                       "agent_seconds": time.monotonic() - start if args.action == "loop" else None}
            write(pending, request)
        row = record_trial(folder, spec, data, base, records, request["raw"], request["agent_seconds"])
        pending.unlink()
        records.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.action != "loop":
            break


def summary(root, spec, data, base, confirm):
    winners = {}
    output = {"profile": spec["profile"], "track": spec["track"], "agent": spec["agent"],
              "model": spec["model"], "seed": spec["seed"], "baseline_bpb": base["val_bpb"],
              "spec_id": identity(spec)}
    for arm in ARMS:
        records = records_for(root / arm, base)
        best = incumbent(base, records)
        path = root / arm / f"trial-{best['round']:02}.ptz" if best["round"] else root / "baseline.ptz"
        winners[arm] = (path, best)
        output[arm] = {"attempts": len(records), "winner": best["round"], "val_bpb": best["val_bpb"],
                       "dev_gain": base["val_bpb"] - best["val_bpb"],
                       "training_seconds": sum(r.get("training_seconds", 0) for r in records),
                       "agent_seconds": sum(r.get("agent_seconds") or 0 for r in records),
                       "kept_rounds": [r["round"] for r in records if r["kept"]],
                       "config": best["config"], "invalid_or_failed": sum(r["status"] != "ok" for r in records),
                       "model_sha256": best["model_sha256"], "last_record": records[-1]["checksum"] if records else None}
    if all(output[a]["attempts"] == ROUNDS for a in ARMS):
        output["dev_fixed_minus_adaptive"] = output["fixed"]["val_bpb"] - output["adaptive"]["val_bpb"]
    if confirm:
        if any(output[a]["attempts"] != ROUNDS for a in ARMS):
            raise ValueError("Finish both arms before confirmation")
        from lab.trainer import evaluate, training_device
        lock_path = root / "winners.json"
        if lock_path.exists() and read(lock_path) != output:
            raise ValueError("Locked results changed")
        if not lock_path.exists():
            write(lock_path, output)
        scores = root / "confirmation.json"
        if not scores.exists():
            device = training_device(spec["profile"])
            winners["baseline"] = (root / "baseline.ptz", base)
            bpb = {k: evaluate(p, record["model_sha256"], data, "confirm", device)
                   for k, (p, record) in winners.items()}
            write(scores, {"winner_lock": identity(output), "confirm_bpb": bpb,
                           "confirm_fixed_minus_adaptive": bpb["fixed"] - bpb["adaptive"]})
        result = read(scores)
        if result["winner_lock"] != identity(output):
            raise ValueError("Confirmation does not match locked winners")
        output["confirmation"] = result
    return output


def parse_edits(values):
    edits = {}
    for item in values:
        key, sep, raw = item.partition("=")
        if not sep or not key or not raw or key in edits:
            raise ValueError(f"Expected unique FIELD=VALUE arguments, got {item!r}")
        try:
            edits[key] = json.loads(raw)
        except json.JSONDecodeError:
            edits[key] = raw
    return edits


def configured_run(args):
    track, profile = args.config, args.profile
    info = dict(track=track, profile=profile, budget=PROFILES[profile])
    if track == "optimizer_grid":
        from lab.lookup_space import GRID, SEED, TARGET

        if args.seed != SEED or args.set:
            raise ValueError(f"Optimizer grid uses seed {SEED} and a registered design")
        if args.action == "show":
            return dict(info, grid=GRID, configurations=TARGET)
        if not 1 <= args.limit <= TARGET:
            raise ValueError(f"Choose --limit between 1 and {TARGET}")
        from lookup import worker, export_table

        args.out.mkdir(parents=True, exist_ok=False)
        worker(argparse.Namespace(profile=profile, folder=args.out, eager=False, stop=args.limit,
                                  seconds=float("inf"), limit=0))
        return export_table(args.out, check_models=True)
    if getattr(args, "limit", 1) != 1:
        raise ValueError("--limit applies only to optimizer_grid")
    config = training_config(track, profile, parse_edits(args.set) if args.set else None)
    if args.action == "show":
        return dict(info, baseline=baseline(profile, track), axes=allowed(track, profile), config=config)
    spec, data = experiment(profile, track, args.seed, "configured", "none")
    spec["config"] = config
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "spec.json", spec)
    result = measured(config, spec, data, args.out / "model.ptz")
    record = dict(result, config=config, seed=args.seed, track=track, spec_id=identity(spec))
    write(args.out / "result.json", record)
    if record["status"] != "ok":
        raise ValueError(f"Training failed: {record['status']}")
    return record


def main():
    parser = argparse.ArgumentParser(description="Controlled autoresearch experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", help="Build frozen train, development and confirmation data")
    prep.add_argument("--profile", required=True, choices=PROFILES)
    prep.add_argument("--source-dir", type=Path, help="Existing ClimbMix parquet shard directory")
    for action, help_text in [("show", "Inspect a training config without running it"),
                              ("train", "Train and evaluate a configuration in a fresh directory")]:
        command = commands.add_parser(action, help=help_text)
        command.add_argument("--config", type=track_name, choices=TRAINING_TRACKS, required=True,
                             metavar="TRACK_OR_PATH", help="Track name or JSON path in configs/training")
        command.add_argument("--profile", choices=PROFILES, default="smoke")
        command.add_argument("--seed", type=int, choices=SEEDS, default=42)
        command.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                             help="Edit the baseline. Without --set, use the track sample.")
        if action == "train":
            command.add_argument("--out", required=True, type=Path, help="New run directory")
            command.add_argument("--limit", type=int, default=1, help="Optimizer grid rows to train")
    init = commands.add_parser("init", help="Lock settings and train a shared baseline for the two arms")
    init.add_argument("run", type=Path)
    init.add_argument("--track", "--config", dest="track", type=track_name, required=True, choices=TRACKS)
    init.add_argument("--profile", choices=PROFILES, default="smoke")
    init.add_argument("--seed", type=int, choices=SEEDS, default=42)
    init.add_argument("--agent", required=True, help="Harness name and version")
    init.add_argument("--model", required=True, help="Provider and exact model revision, or manual for a human pilot")
    for name in ("brief", "step", "resume", "loop", "summary", "confirm"):
        command = commands.add_parser(name)
        command.add_argument("run", type=Path)
        if name in ("brief", "step", "resume", "loop"):
            command.add_argument("arm", choices=ARMS)
        if name == "step":
            command.add_argument("proposal", type=Path)
        if name == "loop":
            command.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action in ("show", "train"):
        print(json.dumps(configured_run(args), indent=2))
        return
    if args.action == "prepare":
        path = ROOT / "data" / ("research-" + args.profile)
        path.parent.mkdir(exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=0):
            if not path.exists():
                prepare(args.profile, path, args.source_dir)
            print(json.dumps(corpus(args.profile)[1], indent=2))
        return
    if args.action == "init":
        args.run.mkdir(parents=True, exist_ok=True)
    elif not (args.run / "spec.json").is_file():
        parser.error("Unknown run. Use init first.")
    with FileLock(str(args.run / ".lock"), timeout=0):
        if args.action == "init":
            result = initialize(args)
        else:
            spec, data, base = load_run(args.run)
            if args.action not in ("summary", "confirm"):
                advance(args, spec, data, base)
                return
            result = summary(args.run, spec, data, base, args.action == "confirm")
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, Timeout, OSError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
