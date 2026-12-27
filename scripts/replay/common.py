import csv
import json
import math
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OPT = RESULTS / "optimizer_harness"
BLK = RESULTS / "blocks" / "runs"
GRID = BLK / "blocks-lookup"
SELF = RESULTS / "self_edit"
DOMAINS = RESULTS / "hypothesis_domains"
SEEDS = ("42", "43", "44")
CLIENTS = ("codex", "pi", "opencode", "dsh", "claude", "claw")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_bytes())


def close(a, b, tol=1e-12):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol), (a, b)


def config(row, fields):
    return tuple(row[k] for k in fields)


@lru_cache(None)
def flips(n):
    return np.asarray(list(product((-1, 1), repeat=n)))


@lru_cache(None)
def draws(seed, n):
    return np.random.default_rng(seed).integers(0, n, (50000, n))


def paired(rows, a, b, table):
    ids = sorted(
        {seed for g, m, seed in rows if (g, m) == a} & {seed for g, m, seed in rows if (g, m) == b}
    )
    assert len(ids) == int(table.get("N", 10))
    metric = table["metric"]
    diff = np.array([float(rows[a + (s,)][metric]) - float(rows[b + (s,)][metric]) for s in ids])
    p = np.mean(np.abs(flips(len(ids)) @ diff / len(ids)) >= abs(diff.mean()) - 1e-12)
    if "ci_lower" in table or "ci025" in table:
        seed, low, high = (
            (71293, "ci_lower", "ci_upper") if "ci_lower" in table else (5120, "ci025", "ci975")
        )
        bounds = np.quantile(diff[draws(seed, len(diff))].mean(axis=1), [0.025, 0.975])
        close(bounds[0], table[low])
        close(bounds[1], table[high])
        if "pair_sd" in table:
            close(diff.std(ddof=1), table["pair_sd"])
    close(diff.mean(), table.get("difference") or table.get("mean_difference") or table["delta"])
    close(p, table.get("exact_p") or table["permutation_p"])
    for k, value in zip(("wins", "ties", "losses"), (sum(diff < 0), sum(diff == 0), sum(diff > 0))):
        assert value == int(table[k]), (a, b, metric, k, value, table[k])
    if a[1] == "evolve" and b[1] == "fixed" and metric in ("bpb20", "best20", "fresh", "transfer"):
        print(
            f"  {a[0]} {metric} gain {-diff.mean():+.6f}   W/T/L {table['wins']}/{table['ties']}/{table['losses']}   p={p:g}"
        )


def check_domain(name, rows, keys, score):
    table = load(DOMAINS / f"{name}.json")
    assert len(table["rows"]) == len(rows)
    src = {config(q, keys): float(q[score]) for q in rows}
    assert len(src) == len(rows)
    assert set(src) == {tuple(row["x"]) for row in table["rows"]}
    for row in table["rows"]:
        assert row["n"] == 1
        close(src[tuple(row["x"])], row["y"])
