"""Run from the CSCI5120-GP root. Auxiliary checks and dev-only ablations."""
import argparse
import contextlib
import csv
import io
import itertools
import math
import statistics
import sys
from pathlib import Path

if not (Path("lab/trainer.py").is_file() and Path("research.py").is_file()):
    sys.exit("Run this script from the CSCI5120-GP repository root.")
sys.path.insert(0, str(Path.cwd()))

from lab.protocol import PROFILES, SEEDS, TRACKS, baseline, identity, read, write


def coverage(train_file):
    """Replay the depth sampler on CPU and count distinct next-token positions."""
    import numpy as np
    import torch

    spec = PROFILES["team"]
    n = len(np.load(train_file, mmap_mode="r", allow_pickle=False))
    ctx = baseline("team")["context"]
    steps = spec["steps"]
    if not steps:
        sys.exit("Use the fixed-step version of the repository.")
    per_micro = spec["micro_tokens"] // ctx
    accumulation = spec["batch_tokens"] // spec["micro_tokens"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "steps", "corpus_tokens", "target_tokens", "distinct_targets", "percent_of_corpus"])
    for seed in SEEDS:
        generator = torch.Generator().manual_seed(seed + 1)
        seen = np.zeros(n, dtype=bool)
        for _ in range(steps * accumulation):
            starts = torch.randint(n - ctx, (per_micro, 1), generator=generator)
            for start in starts.flatten().tolist():
                seen[start+1:start+ctx+1] = True
        writer.writerow([seed, steps, n, steps * spec["batch_tokens"], int(seen.sum()), f"{100*seen.mean():.4f}"])


def gradient_check(u, r):
    """Compare tied gradients to the sum from independent clones at each use."""
    import copy
    import torch
    from lab.trainer import build_model

    torch.manual_seed(42)
    cfg = dict(baseline("smoke"), unique_layers=u, repeats=r)
    tied = build_model(cfg, "smoke", torch.device("cpu"))
    # Nonzero projections let us test attention, MLP and value gradients on step one.
    with torch.no_grad():
        for block in list(tied.transformer.h)[:u]:
            block.attn.c_proj.weight.normal_(std=.015)
            block.mlp.c_proj.weight.normal_(std=.015)
    free = copy.deepcopy(tied)
    for i in range(u, u*r):
        free.transformer.h[i] = copy.deepcopy(tied.transformer.h[i])
        if str(i) in tied.value_embeds:
            free.value_embeds[str(i)] = copy.deepcopy(tied.value_embeds[str(i)])
    tokens = torch.randint(0, cfg["vocab_size"], (2, 65))
    losses = []
    for model in (tied, free):
        loss = model(tokens[:, :-1], tokens[:, 1:].contiguous())
        loss.backward()
        losses.append(loss.item())
    assert losses[0] == losses[1]
    # Each path in the unrolled model maps to a single original parameter.
    sums = {}
    for name, param in free.named_parameters():
        key = id(tied.get_parameter(name))
        sums[key] = sums.get(key, 0) + param.grad
    errors = []
    for param in tied.parameters():
        expected = sums[id(param)]
        assert param.grad.abs().max().item() > 0
        torch.testing.assert_close(param.grad, expected, atol=1e-7, rtol=1e-5)
        errors.append((param.grad - expected).abs().max().item())
    print(f"{u}x{r} smoke gradient check passed, max abs error {max(errors):.3g}", file=sys.stderr)


def check():
    """Check team structures and smoke gradients on CPU with synthetic tokens."""
    import torch
    from lab.trainer import build_model, optimizer_for

    torch.set_num_threads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["unique_layers", "repeats", "effective_depth", "parameters",
                  "unique_value_embeddings", "residual_scalars", "windows",
                  "same_initial_wte_as_r1", "same_initial_q0_as_r1"])
    space = TRACKS["depth"]
    for u, r in itertools.product(space["unique_layers"], space["repeats"]):
        cfg = dict(baseline("team"), unique_layers=u, repeats=r)
        torch.manual_seed(42)
        m = build_model(cfg, "team", torch.device("cpu"))
        h, ve = m.transformer.h, m.value_embeds
        assert len(h) == u*r and len({id(b) for b in h}) == u
        assert all(b is h[i % u] for i, b in enumerate(h))
        assert set(ve) == {str(i) for i in range(1, u*r, 2)}
        assert all(v is ve[str(int(i) % u)] for i, v in ve.items())
        nve = len({id(v) for v in ve.values()})
        assert nve == u // 2
        assert m.resid_lambdas.numel() == m.x0_lambdas.numel() == u*r
        with contextlib.redirect_stdout(io.StringIO()):
            opt = optimizer_for(m, cfg)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in m.parameters()}
        n = sum(p.numel() for p in m.parameters())
        assert n == 4194304 + 1245216*u + 2*u*r, "Team architecture changed"
        w, q = m.transformer.wte.weight.detach(), h[0].attn.c_q.weight.detach()
        if r == 1:
            w1, q1 = w.clone(), q.clone()
        windows = "".join("L" if size[0] == cfg["context"] else "S" for size in m.window_sizes)
        out.writerow([u, r, u*r, n, nve, 2*u*r, windows, torch.equal(w, w1), torch.equal(q, q1)])
        del m, h, ve, opt, w, q
    for u, r in [(4, 2), (6, 2), (2, 3)]:
        gradient_check(u, r)


def panel(profile, seed, third_only=False):
    steps = PROFILES[profile]["steps"]
    name = "ablation-third" if third_only else "ablation"
    folder = Path("runs") / f"{name}-{profile}-{steps}steps-depth-{seed}"
    order = [(4, 1), (4, 2), (8, 1)]
    offset = SEEDS.index(seed)
    return folder, ([(4, 3)] if third_only else order[offset:] + order[:offset])


def ablate(profile, seed, third_only=False):
    """Separate, predeclared comparison. Never accesses confirmation scores."""
    from filelock import FileLock
    from research import experiment, measured
    from lab.protocol import digest

    spec, data = experiment(profile, "depth", seed, "ablation", "no-proposer")
    steps = spec["fixed"]["steps"]
    if not steps:
        sys.exit("Use the fixed-step version of the repository.")
    root, order = panel(profile, seed, third_only)
    root.mkdir(parents=True, exist_ok=True)
    failed = []
    with FileLock(str(root / ".lock"), timeout=0):
        spec["ablation_order"] = [list(pair) for pair in order]
        path = root / "ablation_spec.json"
        if path.exists():
            if read(path) != spec:
                sys.exit("Ablation settings changed. Preserve the old results separately.")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                sys.exit("Unexpected files in ablation directory.")
            write(path, spec)
        for u, r in order:
            cfg = dict(spec["baseline"], unique_layers=u, repeats=r)
            result, model = root / f"{u}x{r}.json", root / f"{u}x{r}.ptz"
            if result.exists():
                row = read(result)
                if row["spec_id"] != identity(spec) or row["config"] != cfg:
                    sys.exit(f"Inconsistent record {result}")
                if "model_sha256" in row and digest(model.read_bytes()) != row["model_sha256"]:
                    sys.exit(f"Check the artifact {model}")
            else:
                print(f"Starting {profile} ablation {seed} {u}x{r}", flush=True)
                try:
                    metrics = measured(cfg, spec, data, model)
                except (FloatingPointError, RuntimeError, MemoryError) as e:
                    metrics = {"status": "failed", "reason": str(e)[:500]}
                row = dict(metrics, config=cfg, spec_id=identity(spec), seed=seed, profile=profile)
                write(result, row)
            print(result, row["status"], "dev BPB", row.get("val_bpb"), flush=True)
            if row["status"] == "failed":
                failed.append(str(result))
    if failed:
        sys.exit("Training failure recorded. Inspect " + ", ".join(failed))


def compare(profile, include_third):
    """Check the registered runs and compute within-seed dev BPB contrasts."""
    from lab.protocol import BYTE_LIMIT, digest

    by_seed = {}
    shared = None
    for seed in SEEDS:
        rows = by_seed[seed] = {}
        for third in ([False, True] if include_third else [False]):
            root, order = panel(profile, seed, third)
            spec = read(root / "ablation_spec.json")
            if (spec["seed"] != seed or spec["profile"] != profile or spec["track"] != "depth"
                    or spec["fixed"] != PROFILES[profile] or spec["baseline"] != baseline(profile)
                    or spec["ablation_order"] != [list(pair) for pair in order]):
                sys.exit(f"Unexpected settings in {root}")
            common = {k: v for k, v in spec.items() if k not in ("seed", "ablation_order")}
            if shared is not None and common != shared:
                sys.exit(f"Different code, environment, or dataset in {root}")
            shared = common
            for u, r in order:
                key = f"{u}x{r}"
                rec = read(root / (key + ".json"))
                cfg = dict(spec["baseline"], unique_layers=u, repeats=r)
                if (rec["spec_id"] != identity(spec) or rec["config"] != cfg
                        or (rec["seed"], rec["profile"]) != (seed, profile)):
                    sys.exit(f"Invalid row in {root}/{key}")
                fixed = spec["fixed"]
                if rec["status"] not in ("ok", "oversize", "failed"):
                    sys.exit(f"Unexpected status in {root}/{key}")
                if rec["status"] != "failed":
                    if (rec["steps"] != fixed["steps"] or rec["tokens"] != fixed["steps"] * fixed["batch_tokens"]
                            or digest((root / (key + ".ptz")).read_bytes()) != rec["model_sha256"]
                            or (rec["artifact_bytes"] > BYTE_LIMIT) != (rec["status"] == "oversize")):
                        sys.exit(f"Budget or artifact mismatch in {root}/{key}")
                if rec["status"] == "ok" and not (math.isfinite(rec["val_bpb"]) and rec["val_bpb"] > 0):
                    sys.exit(f"Invalid BPB in {root}/{key}")
                rows[key] = rec

    pairs = [("4x1", "4x2"), ("8x1", "4x2"), ("4x1", "8x1")]
    if include_third:
        pairs.append(("4x2", "4x3"))
    print(f"# Depth ablation / {profile} / dev BPB\n")
    if profile == "smoke":
        print("CPU software validation only.\n")
    print("| Seed | U×R | Status | Dev BPB | Parameters | Bytes | Train s | Tokens/s | Peak MiB |")
    print("|---:|:---|:---|---:|---:|---:|---:|---:|---:|")
    for seed, rows in by_seed.items():
        for key, rec in sorted(rows.items()):
            bpb = f"{rec['val_bpb']:.6f}" if rec["status"] == "ok" else "NA"
            time_s = rec.get("training_seconds")
            rate = round(rec["tokens"] / time_s) if time_s else "NA"
            print(f"| {seed} | {key} | {rec['status']} | {bpb} | {rec.get('parameters', 'NA')} | "
                  f"{rec.get('artifact_bytes', 'NA')} | {round(time_s, 2) if time_s else 'NA'} | {rate} | "
                  f"{round(rec['peak_vram_mib'], 1) if 'peak_vram_mib' in rec else 'NA'} |")
    print("\nPositive BPB differences favor the model on the right.\n")
    print("| Left − right | 42 | 43 | 44 | Mean | Sample SD | Valid pairs |")
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for a, b in pairs:
        values, cells = [], []
        for rows in by_seed.values():
            if rows[a]["status"] == rows[b]["status"] == "ok":
                delta = rows[a]["val_bpb"] - rows[b]["val_bpb"]
                values.append(delta)
                cells.append(f"{delta:+.6f}")
            else:
                cells.append("NA")
        mean = f"{statistics.mean(values):+.6f}" if values else "NA"
        sd = f"{statistics.stdev(values):.6f}" if len(values) > 1 else "NA"
        print(f"| {a} − {b} | {' | '.join(cells)} | {mean} | {sd} | {len(values)} |")


def curves(roots):
    """Export both development trajectories, including invalid proposals."""
    from research import ARMS, records_for
    from lab.harness import options

    cols = ["profile", "seed", "arm", "round", "policy_route", "effective_route",
            "allowed_fields", "changed_field", "decision_after_round", "status", "kept",
            "unique_layers", "repeats", "effective_depth", "parameters", "artifact_bytes",
            "steps", "tokens", "training_seconds", "tokens_per_s", "peak_vram_mib", "agent_seconds",
            "val_bpb", "best_dev_bpb", "best_unique_layers", "best_repeats"]
    out = csv.DictWriter(sys.stdout, cols, extrasaction="ignore", lineterminator="\n")
    out.writeheader()
    for root in roots:
        spec, base = read(root / "spec.json"), read(root / "baseline.json")
        if spec["track"] != "depth" or base["spec_id"] != identity(spec):
            sys.exit(f"Unexpected experiment {root}")
        for arm in ARMS:
            best = base
            history = []
            for row in [base, *records_for(root / arm, base)]:
                route = effective = fields = decision = changed = None
                if row["round"]:
                    _, policy, choices, _ = options(spec, base, history)
                    if row["policy"] != policy:
                        sys.exit("Check the stored policy and repository version.")
                    route = effective = policy["route"]
                    if route.startswith("focus:") and route.split(":", 1)[1] not in choices:
                        effective = "broaden"
                    fields = "|".join(choices)
                    changed = next(iter(row.get("proposal", {}).get("change", {})), None)
                    if row["next_policy"] != policy:
                        decision = row["next_policy"].get("decision")
                    history.append(row)
                if row.get("kept"):
                    best = row
                cfg, sec = row.get("config", {}), row.get("training_seconds")
                u, r = cfg.get("unique_layers"), cfg.get("repeats")
                out.writerow(dict(row, arm=arm, profile=spec["profile"], seed=spec["seed"],
                                  policy_route=route, effective_route=effective, allowed_fields=fields,
                                  changed_field=changed, decision_after_round=decision,
                                  unique_layers=u, repeats=r, effective_depth=u*r if u else None,
                                  tokens_per_s=row["tokens"]/sec if sec else None,
                                  best_dev_bpb=best["val_bpb"],
                                  best_unique_layers=best["config"]["unique_layers"],
                                  best_repeats=best["config"]["repeats"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check", help="Audit all 18 team configurations on CPU")
    sampler = sub.add_parser("coverage", help="Replay depth sampling on CPU for all three seeds")
    sampler.add_argument("--train-file", type=Path, default=Path("data/research-team/train-8192.npy"))
    a = sub.add_parser("ablate", help="Dev only. Three fixed-step runs per seed.")
    a.add_argument("--profile", choices=["smoke", "team"], required=True)
    a.add_argument("--seed", type=int, choices=SEEDS, required=True)
    a.add_argument("--third-only", action="store_true", help="Run only the optional 4x3 extension")
    report = sub.add_parser("compare", help="Validate all three seeds and print a paired Markdown report")
    report.add_argument("--profile", choices=["smoke", "team"], required=True)
    report.add_argument("--include-third", action="store_true")
    c = sub.add_parser("curves", help="Print CSV for paired depth runs")
    c.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "check":
        if not __debug__:
            sys.exit("Run check without python -O.")
        check()
    elif args.action == "coverage":
        coverage(args.train_file)
    elif args.action == "ablate":
        ablate(args.profile, args.seed, args.third_only)
    elif args.action == "compare":
        compare(args.profile, args.include_third)
    else:
        curves(args.roots)
