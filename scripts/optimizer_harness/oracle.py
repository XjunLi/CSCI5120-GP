import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / 'results' / 'optimizer_harness'


def read(name, digest):
    raw = (ROOT / name).read_bytes().replace(b'\r\n',b'\n')
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Unexpected version of {name}')
    return list(csv.DictReader(io.StringIO(raw.decode('utf8'))))


def dataset():
    design = read('design.csv', 'f47461bb1dac4adce9cb91b7480b2b6aea4bab53dc7e9c7225d1ccd4b3167ea4')
    table = read('measurements.csv', '5317689c33ab9acd2aab82ca0eaac1cffb498ca9fbea2a03f69e616bad91db19')
    if len(table) != 1000 or len(design) != 1000:
        raise ValueError('Incomplete grid')
    values = {}
    for i, (d, r) in enumerate(zip(design, table)):
        value = float(r['val_bpb'])
        if (r['status'] != 'ok' or int(r['index']) != i or not math.isfinite(value)
                or any(d[k] != r[k] for k in d)):
            raise ValueError(f'Unexpected row at index {i}')
        values[i] = value
    return values


def serve(values, budget, trace):
    asked = set()
    best = math.inf
    for line in sys.stdin:
        key = line.strip()
        idx = int(key) if key.isascii() and key.isdigit() and len(key) <= 4 else -1
        if idx not in values:
            result = dict(error='invalid_index')
        elif idx in asked:
            result = dict(error='duplicate', index=idx)
        elif len(asked) == budget:
            result = dict(error='budget_exhausted')
        else:
            asked.add(idx)
            best = min(best, values[idx])
            result = dict(index=idx, val_bpb=values[idx], best_bpb=best)
        result.update(used=len(asked), remaining=budget-len(asked))
        out = json.dumps(result, separators=(',', ':'))
        if trace is not None:
            print(out, file=trace, flush=True)
        print(out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget', type=int, required=True)
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args()
    if not 1 <= args.budget <= 1000:
        parser.error('budget must be between 1 and 1000')
    scores = dataset()
    if args.trace:
        with args.trace.open('x', encoding='utf8') as log:
            serve(scores, args.budget, log)
    else:
        serve(scores, args.budget, None)
