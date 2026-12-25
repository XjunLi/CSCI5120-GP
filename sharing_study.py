"""Enumerate depth_plus or run a predeclared, dev-only eight-layer ablation."""
import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from filelock import FileLock
from lab.protocol import (PROFILES, SEEDS, baseline, digest, identity, read, write)
from lab.sharing import TIES, SPACE, configurations, parameter_count
from research import experiment, measured


def plan(profile):
    """Three independent tying factors crossed at 8 blocks, plus one layout contrast."""
    base = baseline(profile, "depth_plus")
    for mask in product((True, False), repeat=3):
        name = "".join(letter for letter, tied in zip("AMV", mask) if tied)
        if any(mask):
            yield name, base | dict(zip(TIES, mask))
        else:
            yield "none", base | {"unique_layers": 8, "repeats": 1}
    yield "AMV-pairs", base | {"layout": "pairs"}


def inventory(full):
    lookup = {identity(c): label for label,c in plan("team")}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["study_case", *SPACE, "effective_depth", "parameters", "steps", "tokens"])
    entries = ((baseline("team") | c for c in configurations()) if full
               else (c for _,c in plan("team")))
    budget = PROFILES["team"]
    for c in entries:
        writer.writerow([lookup.get(identity(c), ""), *(c[k] for k in SPACE),
                         c["unique_layers"] * c["repeats"], parameter_count(c,budget["width"]),
                         budget["steps"], budget["steps"] * budget["batch_tokens"]])


def run(root, profile, seed):
    spec, data = experiment(profile,"depth_plus",seed,"ablation","predeclared")
    cases = list(plan(profile))
    start = (seed - SEEDS[0]) * 3
    cases = cases[start:] + cases[:start]
    spec.update(cases=cases, script=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))
    key = identity(spec)
    root.mkdir(exist_ok=True,parents=True)
    with FileLock(str(root)+".lock", timeout=0):
        path = root/"study.json"
        if path.exists():
            if identity(read(path)) != key:
                raise ValueError("Study metadata changed. Choose a fresh directory.")
        elif any(root.iterdir()):
            raise ValueError("Choose an empty directory.")
        else:
            write(path,spec)
        for label,c in cases:
            out = root/(label+".json")
            model = root/(label+".ptz")
            cached = out.is_file()
            if cached:
                row = read(out)
            else:
                row = dict(measured(c,spec,data,model),spec_id=key,seed=seed,config=c)
            if (row["spec_id"] != key or row["config"] != c or row["seed"] != seed
                    or row["model_sha256"] != digest(model.read_bytes())
                    or row["parameters"] != parameter_count(c,spec["fixed"]["width"])
                    or row["steps"] != spec["fixed"]["steps"]
                    or row["tokens"] != spec["fixed"]["steps"] * spec["fixed"]["batch_tokens"]):
                raise ValueError("Mismatched result: "+label)
            if not cached:
                write(out,row)
            print(label, "cached" if cached else "new", row["status"], row.get("val_bpb"),
                  row["artifact_bytes"], flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="action", required=True)
    commands.add_parser("inventory")
    commands.add_parser("plan")
    train=commands.add_parser("run")
    train.add_argument("directory",type=Path)
    train.add_argument("--profile",choices=PROFILES,default="smoke")
    train.add_argument("--seed",type=int,choices=SEEDS,default=42)
    args=cli.parse_args()
    if args.action=="run":
        run(args.directory,args.profile,args.seed)
    else:
        inventory(args.action=="inventory")
