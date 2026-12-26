"""Audit ROOT/domain/seed/arm.json and summarize only complete, comparable searches."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


FIELDS = ("hypothesis", "reflection", "test", "program", "instruction")
VERSIONS = ("version", "protocol_version", "runner_version", "code_version", "protocol_sha256",
            "script_sha256", "runner_sha256", "code_sha256", "model", "model_sha256")
EPS = 1e-12


def exact_p(differences):
    """Two-sided paired sign flips on unrounded BPB differences."""
    if not differences:
        return None
    threshold = abs(math.fsum(differences)) - EPS
    if threshold <= 0:
        return 1.0
    values = [abs(d) for d in differences if d]
    if len(values) > 40:
        raise ValueError("Exact sign-flip calculation supports up to 40 nonzero pairs")

    def sums(xs):
        result = [0.]
        for x in xs:
            result = [s + v for s in result for v in (-x, x)]
        return result

    split = len(values) // 2
    left = sorted(sums(values[:split]))
    hits = sum(bisect_right(left, -threshold - s) + len(left) - bisect_left(left, threshold - s)
               for s in sums(values[split:]))
    return hits / (1 << len(values))


def unique_keys(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError(f"duplicate JSON field {k}")
        result[k] = v
    return result


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def read_table(folder, domain):
    raw = (folder / (domain + ".json")).read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_keys)
    check(data["domain"] == domain, "incorrect table domain")
    check(len({tuple(r["x"]) for r in data["rows"]}) == len(data["rows"]), "duplicate table configuration")
    return hashlib.sha256(raw).hexdigest(), data


def audit(data, table):
    rows, budget = data["rows"], data["budget"]
    check(data.get("complete") is True, "incomplete")
    check(isinstance(rows, list) and type(budget) is int and budget >= 2 and len(rows) == budget, "budget mismatch")
    digest = data["table_sha256"]
    check(isinstance(digest, str) and digest.strip(), "missing table digest")
    if table:
        check(digest == table[0], "incorrect table digest")
        check(budget == table[1]["budget"], "budget differs from table")
    seen, best = set(), math.inf
    for t, r in enumerate(rows, 1):
        idx, y = r["index"], r["bpb"]
        check(type(r["t"]) is int and r["t"] == t, f"out of sequence at query {t}")
        check(type(idx) is int and idx >= 0 and idx not in seen, f"invalid or repeated index at query {t}")
        seen.add(idx)
        check(number(y) and number(r["best"]), f"invalid BPB at query {t}")
        if table:
            pool = table[1]["rows"]
            check(idx < len(pool) and abs(pool[idx]["y"] - y) <= EPS, f"table score mismatch at query {t}")
            if "x" in r:
                check(r["x"] == pool[idx]["x"], f"table design mismatch at query {t}")
        if t > 3 and data["arm"] in {"fixed", "memory"}:
            check(r.get("program") == rows[2].get("program"), f"frozen program changed at query {t}")
            check(r.get("width") == rows[2].get("width"), f"frozen shortlist width changed at query {t}")
            if data["arm"] == "fixed":
                check(r.get("instruction") == rows[2].get("instruction"), f"fixed instruction changed at query {t}")
        if "shortlist" in r:
            check(idx in r["shortlist"] and not seen.intersection(r["shortlist"]) - {idx},
                  f"invalid shortlist at query {t}")
        if "initial_policy_shortlist" in r:
            check(r.get("outside_initial") is (idx not in r["initial_policy_shortlist"]),
                  f"incorrect initial-policy comparison at query {t}")
        if t > 1 and "improved" in r:
            check(r["improved"] is (y < best), f"incorrect improvement at query {t}")
        best = min(best, y)
        check(abs(best - r["best"]) <= EPS, f"incorrect best at query {t}")


def trace_counts(run):
    counts = Counter()
    prior = {"program": "", "instruction": ""}
    for i, row in enumerate(run["rows"][2:], 2):
        changed = False
        for f in FIELDS:
            val = row.get(f)
            if not isinstance(val, str) or not val.strip():
                continue
            val = val.strip()
            counts[f + "_nonempty"] += 1
            if f in prior:
                if prior[f] and prior[f] != val:
                    counts[f + "_changes"] += 1
                    changed = True
                prior[f] = val
        counts["decisions"] += 1
        counts["constant_rankings"] += row.get("score_levels")==1
        if i>=3 and row.get("width")!=run["rows"][i-1].get("width"):
            counts["width_changes"] += 1
            changed = True
        counts["revision_steps"] += changed
        improved = row["bpb"] < run["rows"][i - 1]["best"]
        if i >= 3 and "initial_policy_shortlist" in row:
            counts["shadow_queries"] += 1
            counts["outside_initial"] += row["outside_initial"]
            counts["shadow_improvements"] += improved
            counts["outside_improvements"] += row["outside_initial"] and improved
        pred = row.get("prediction")
        if pred in ("better", "worse"):
            counts["predictions"] += 1
            counts["hits"] += (pred == "better") == improved
    return counts


def average(values):
    return mean(values) if values else None


def ratio(a, b):
    return a / b if b else None


def summarize(identity, arm, expected, paths, complete):
    counts, visited = Counter(), set()
    for data in complete:
        counts.update(trace_counts(data))
        visited.update(r["index"] for r in data["rows"])
    out = dict(identity, arm=arm, expected=expected, files=len(paths), complete=len(complete),
               distinct_choices=len(visited), q6_bpb=average([r["rows"][5]["best"] for r in complete
                                                            if len(r["rows"]) >= 6]),
               final_bpb=average([r["rows"][-1]["best"] for r in complete]))
    for field in ("decisions", "program_changes", "instruction_changes", "revision_steps", "predictions", "hits",
                  "shadow_queries", "outside_initial", "shadow_improvements", "outside_improvements",
                  "width_changes", "constant_rankings"):
        out[field] = counts[field]
    out["reviews"] = sum(bool(r.get("conclusion")) for r in complete)
    out["prediction_accuracy"] = ratio(counts["hits"], counts["predictions"])
    for name in FIELDS:
        out[name + "_fraction"] = ratio(counts[name + "_nonempty"], counts["decisions"])
    return out


def pair_stats(identity, pairs, step, baseline, challenger):
    delta = [row[f"gain_{step}"] for row in pairs]
    out = dict(identity, baseline=baseline, challenger=challenger, checkpoint=step, n=len(delta),
               gain=average(delta), wins=sum(v > EPS for v in delta), ties=sum(abs(v) <= EPS for v in delta),
               losses=sum(v < -EPS for v in delta), p=exact_p(delta),
               q3_matches=sum(row["q3_match"] is True for row in pairs))
    for arm in (baseline, challenger):
        out[arm + "_bpb"] = average([row[f"{arm}_{step}"] for row in pairs])
    return out


def pair_runs(domain, scope, attempts, valid, baseline, challenger):
    groups, excluded = defaultdict(list), []
    for seed in scope:
        reasons = [f"{arm} {'invalid' if (domain, seed, arm) in attempts else 'missing'}"
                   for arm in (baseline, challenger) if (domain, seed, arm) not in valid]
        if not reasons:
            (a, f), (b, r) = [valid[domain, seed, arm] for arm in (baseline, challenger)]
            reasons += [field + " mismatch" for field, x, y in zip(("table", "budget", "version"), a, b)
                        if x != y]
            for t in (0, 1):
                u, v = f["rows"][t], r["rows"][t]
                if u["index"] != v["index"] or abs(u["bpb"] - v["bpb"]) > EPS:
                    reasons.append(f"warm-up mismatch at query {t + 1}")
            if min(a[1], b[1]) > 2:
                for field in ("program", "instruction", "width", "index"):
                    if f["rows"][2].get(field) != r["rows"][2].get(field):
                        reasons.append(f"initial {field} mismatch")
            scores = {row["index"]: row["bpb"] for row in f["rows"]}
            if any(abs(scores[row["index"]] - row["bpb"]) > EPS for row in r["rows"] if row["index"] in scores):
                reasons.append("score mismatch on common configurations")
            if not reasons:
                groups[a].append((seed, f, r))
        if reasons:
            excluded.append(dict(domain=domain, seed=seed, baseline=baseline, challenger=challenger, reasons=reasons))
    return groups, excluded


def match(identity, grouped, baseline, challenger):
    matched, stats = [], []
    budget = identity["budget"]
    for seed, f, r in grouped:
        same = (f["rows"][2]["index"] == r["rows"][2]["index"]) if budget > 2 else None
        row = dict(identity, seed=seed, baseline=baseline, challenger=challenger, q3_match=same)
        for step, pos in (("q6", 5), ("final", -1)):
            for arm, data in ((baseline, f), (challenger, r)):
                row[f"{arm}_{step}"] = data["rows"][pos]["best"] if pos < budget else None
            row["gain_" + step] = row[f"{baseline}_{step}"] - row[f"{challenger}_{step}"] if pos < budget else None
        matched.append(row)
    if budget and budget >= 6:
        stats.append(pair_stats(identity, matched, "q6", baseline, challenger))
    stats.append(pair_stats(identity, matched, "final", baseline, challenger))
    return matched, stats


def analyze(root, tables=None, seeds=None, arms=("fixed", "rsi", "uniform")):
    attempts, valid = defaultdict(list), {}
    expected = defaultdict(set)
    versions = defaultdict(set)
    errors, excluded = [], []
    cache = {}
    for path in sorted(root.glob("*/*/*.json")):
        name = path.relative_to(root)
        domain, folder, _ = name.parts
        if not folder.isdecimal():
            continue
        seed, arm = int(folder), path.stem
        expected[domain].add(seed)
        key = (domain, seed, arm)
        attempts[key].append(str(name))
        try:
            d = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
            check((d["domain"], d["seed"], d["arm"]) == key, "path disagrees with run metadata")
            if tables and domain not in cache:
                cache[domain] = read_table(tables, domain)
            audit(d, cache.get(domain))
            fields = {k: d[k] for k in VERSIONS if d.get(k) is not None}
            check(any(str(fields.get(k, "")).strip() for k in VERSIONS[:-2]), "missing protocol version")
            protocol = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
            signature = (d["table_sha256"], d["budget"], protocol)
            versions[domain].add(signature)
            valid[key] = (signature, d)
        except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError) as error:
            errors.append(dict(path=str(name), reason=str(error)))
    for key, files in attempts.items():
        if len(files) > 1:
            valid.pop(key, None)
            errors.append(dict(path=files, reason="duplicate run identity"))
    results, comparisons, pairs = [], [], []
    ablation_stats, ablation_pairs, ablation_excluded = [], [], []
    for domain in sorted(expected):
        scope = sorted(set(seeds) if seeds is not None else expected[domain])
        names = sorted(set(arms) | {arm for dom, _, arm in attempts if dom == domain})
        grouped, reasons = pair_runs(domain, scope, attempts, valid, "fixed", "rsi")
        excluded.extend(reasons)
        controls = {}
        if "memory" in names:
            for left, right in (("fixed", "memory"), ("memory", "rsi")):
                controls[left, right], reasons = pair_runs(domain, scope, attempts, valid, left, right)
                ablation_excluded.extend(reasons)
        for sig in sorted(versions[domain]) or [(None, None, "{}")]:
            digest, budget, protocol = sig
            identity = dict(domain=domain, table_sha256=digest, budget=budget, version=protocol)
            for arm in names:
                keys = [(domain, seed, arm) for seed in scope]
                runs = [valid[k][1] for k in keys if k in valid and valid[k][0] == sig]
                files = [path for k in keys for path in attempts.get(k, ())]
                results.append(summarize(identity, arm, len(scope), files, runs))
            matched, stats = match(identity, grouped[sig], "fixed", "rsi")
            pairs.extend(matched)
            comparisons.extend(stats)
            for (left, right), control in controls.items():
                matched, stats = match(identity, control[sig], left, right)
                ablation_pairs.extend(matched)
                ablation_stats.extend(stats)
    logs = sorted(str(file.relative_to(root)) for file in root.glob("errors/*/*/*.json"))
    return dict(summary=results, pairs=pairs, comparisons=comparisons, invalid_runs=errors, excluded_pairs=excluded,
                failure_log_paths=logs,
                ablation_pairs=ablation_pairs, ablation_stats=ablation_stats, ablation_excluded=ablation_excluded)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def markdown(result):
    def fmt(v):
        return "—" if v is None else f"{v:.6f}" if isinstance(v, float) else str(v)

    def grid(keys, rows):
        return ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + [
            "| " + " | ".join(fmt(row[k]) for k in keys) + " |" for row in rows]

    lines = ["# Search results", "",
             "BPB is the best development score so far. Lower scores are better. The arm means use complete runs.",
             "Queries after the two warm-up steps count toward trace coverage and prediction accuracy. "
             "A revision counts a change in the recorded program or instruction between nonempty versions. "
             "Paired searches share the first two evaluations and the first autonomous decision at query 3.", ""]
    for i, row in enumerate(result["summary"]):
        if not i or any(row[k] != result["summary"][i-1][k] for k in ("domain", "budget", "version", "table_sha256")):
            head = {k: row[k] for k in ("domain", "budget", "version", "table_sha256")}
            def same(record):
                return all(record[k] == v for k, v in head.items())
            lines += [f"## {row['domain']} ({row['budget']} queries)", "",
                      f"Table `{row['table_sha256']}` · version `{row['version']}`", ""]
            lines += grid(("arm", "complete", "expected", "q6_bpb", "final_bpb", "revision_steps",
                           "hits", "predictions", "hypothesis_fraction", "reflection_fraction", "program_fraction",
                           "outside_initial", "outside_improvements"),
                          filter(same, result["summary"]))
            lines += ["", "Paired gain is baseline minus challenger. Positive values favor the challenger. "
                      "The p-value uses all paired sign flips in a two-sided test.", ""]
            lines += grid(("baseline", "challenger", "checkpoint", "n", "q3_matches", "gain", "wins", "ties", "losses", "p"),
                          filter(same, result["comparisons"] + result["ablation_stats"])) + [""]
    lines += ["## Audit", "", f"Invalid runs: {len(result['invalid_runs'])}. "
              f"Excluded pairs: {len(result['excluded_pairs'])}. "
              f"Failure logs, including prior attempts: {len(result['failure_log_paths'])}.", ""]
    lines += [f"- {e['domain']} / {e['seed']} — {', '.join(e['reasons'])}" for e in result["excluded_pairs"]]
    lines += [f"- {e['domain']} / {e['seed']} / {e['baseline']} vs {e['challenger']} — {', '.join(e['reasons'])}"
              for e in result["ablation_excluded"]]
    lines += [f"- {e['path']} — {e['reason']}" for e in result["invalid_runs"]]
    return "\n".join(lines) + "\n"


def parse_seeds(raw):
    if ":" in raw:
        start, stop = map(int, raw.split(":"))
        return list(range(start, stop))
    return [int(n) for n in raw.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True, help="Output file prefix")
    p.add_argument("--tables", type=Path, help="Check table digest, budget and every queried score")
    p.add_argument("--seeds", type=parse_seeds, help="Comma list or half-open start:stop")
    args = p.parse_args()
    if not args.root.is_dir() or (args.tables and not args.tables.is_dir()):
        p.error("Expected an existing input directory")
    if args.seeds == []:
        p.error("Empty seed range")
    result = analyze(args.root, args.tables, args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def dest(suffix):
        return args.out.with_name(args.out.name + suffix)
    if dest(".json").resolve() in {p.resolve() for p in args.root.glob("*/*/*.json")}:
        p.error("Output would overwrite a trajectory")
    dest(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    write_csv(dest(".csv"), result["summary"])
    write_csv(dest(".pairs.csv"), result["pairs"])
    dest(".md").write_text(markdown(result), encoding="utf8")
    print(f"{len(result['pairs'])} matched pairs, {len(result['excluded_pairs'])} excluded pairs, "
          f"{len(result['invalid_runs'])} invalid runs")


if __name__ == "__main__":
    main()
