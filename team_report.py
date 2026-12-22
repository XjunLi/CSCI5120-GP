import argparse
import math
import sys
from pathlib import Path
from statistics import mean, stdev

from lab.protocol import ROUNDS, TRACKS, identity, read
from research import ARMS, records_for, summary


def checked_pair(root):
    spec = read(root / "spec.json")
    base = read(root / "baseline.json")
    if (base["spec_id"] != identity(spec) or base["status"] != "ok" or base["config"] != spec["baseline"]
            or spec["rounds"] != ROUNDS or spec["track"] not in TRACKS):
        raise ValueError(f"{root} has an inconsistent baseline or experiment")
    results = summary(root, spec, None, base, False)
    if "dev_fixed_minus_adaptive" not in results or read(root / "winners.json") != results:
        raise ValueError(f"{root} does not match the locked winners")
    check = read(root / "confirmation.json")
    scores = check["confirm_bpb"]
    if (identity(results) != check["winner_lock"]
            or not all(math.isfinite(scores[k]) and scores[k] > 0 for k in (*ARMS, "baseline"))
            or scores["fixed"] - scores["adaptive"] != check["confirm_fixed_minus_adaptive"]):
        raise ValueError(f"{root} has inconsistent confirmation scores")
    common = {k: v for k, v in spec.items() if k not in ("seed", "track", "allowed")}
    common["input_mode"] = read(root / "input.json")["mode"]
    adaptive = records_for(root / "adaptive", base)
    return common, dict(track=spec["track"], seed=spec["seed"], dev=results["dev_fixed_minus_adaptive"],
                        confirm=check["confirm_fixed_minus_adaptive"], scores=scores,
                        decision=adaptive[-1]["next_policy"].get("decision", "none"),
                        failures=[results[a]["invalid_or_failed"] for a in ARMS])


def report(roots):
    pairs = {}
    protocol = None
    for root in roots:
        common, row = checked_pair(root)
        if protocol is not None and protocol != common:
            raise ValueError("Different agent, model, code, data, hardware, profile or input mode. Report separately.")
        protocol = common
        key = row["track"], row["seed"]
        if key in pairs:
            raise ValueError(f"Duplicate track and seed {key}")
        pairs[key] = row
    print(f"# {protocol['profile']} / {protocol['agent']} / {protocol['model']}\n")
    fixed = protocol["fixed"]
    if fixed.get("steps"):
        print(f"Per completed training run: {fixed['steps']:,} optimizer steps × "
              f"{fixed['batch_tokens']:,} tokens = {fixed['steps'] * fixed['batch_tokens']:,} tokens.\n")
    if protocol["profile"] == "smoke":
        print("CPU software check only.\n")
    print("BPB differences are fixed minus adaptive. Positive values favor adaptive.\n")
    print("| Track | Seed | Dev diff | Confirm base | Fixed | Adaptive | Confirm diff | Failed F/A | Rule |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for key in sorted(pairs):
        r = pairs[key]
        scores = r["scores"]
        print(f"| {r['track']} | {r['seed']} | {r['dev']:+.6f} | {scores['baseline']:.6f} | "
              f"{scores['fixed']:.6f} | {scores['adaptive']:.6f} | {r['confirm']:+.6f} | "
              f"{r['failures'][0]}/{r['failures'][1]} | {r['decision']} |")
    print()
    for track in TRACKS:
        subset = [r for (name, seed), r in sorted(pairs.items()) if name == track]
        if len(subset) > 1:
            values = [r["confirm"] for r in subset]
            print(f"- {track} mean paired confirmation difference {mean(values):+.6f} "
                  f"(SD {stdev(values):.6f}, n={len(values)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize locked paired runs as Markdown")
    parser.add_argument("runs", nargs="+", type=Path)
    try:
        report(parser.parse_args().runs)
    except (ValueError, OSError, KeyError) as error:
        sys.exit(str(error))
