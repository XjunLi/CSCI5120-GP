import argparse
from array import array
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from filelock import FileLock


MAIN = "666d2d7d6d70aa3ea9ab83502498ba583a74ab33"
PLUS = "17bd23f0ec57379decce0160f5c2c86d4f4c139b"
TRAIN_SHA = "16835a41f8b1beae9636e89172fb8d9da96937853f19fec7c97444e2df51389a"
DEV_SHA = "1f9ae9295debdea9f23a2ffb23b78a70c48b7f4342d117c9ebe975121753fdcf"
BPE_SHA = "1bc2f758d4a530a0faa8a2de5bcee223f8ccce31b004dca8a85649319cf13f0b"
SEED = 42
DOMAINS = {
    "depth4090": (PLUS, "depth_plus", 46,
                  "Choose the number of base layers, passes and shared components. "
                  "Stack repeats the entire stack. Pairs repeats adjacent pairs. A single pass uses separate weights."),
    "blocks": (MAIN, "blocks", 72,
               "Choose the KV head count, attention window pattern, MLP and value gate. "
               "S uses half context, L uses full context and the final layer always uses full context."),
    "text4090": (MAIN, "text", 52,
                 "Choose the BPE vocabulary size and training context in tokens. "
                 "Evaluation uses blocks of up to 1024 tokens."),
}


def grid(domain, allowed):
    if domain == "depth4090":
        from lab.sharing import configurations

        return [c for c in configurations()
                if c["unique_layers"] <= (8 if c["repeats"] == 1 else 4)]
    if domain == "text4090":
        allowed = dict(allowed, vocab_size=range(2048, 8193, 512))
    return [dict(zip(allowed, values)) for values in product(*allowed.values())]


def features(delta):
    values = []
    for k, v in delta.items():
        if k.startswith("share_"):
            values.append("shared" if v and delta["repeats"] > 1 else "separate")
        else:
            values.append(str(v))
    return values


def file_sha(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def documents(ids, size, enc, expected):
    import numpy as np

    boundaries = np.flatnonzero(ids == size - 1).tolist()
    if not boundaries or boundaries[0] != 0:
        raise ValueError("Missing document delimiter")
    raw = [enc.decode_bytes(ids[i + 1:j].tolist())
           for i, j in zip(boundaries, boundaries[1:] + [len(ids)])]
    if sha256(b"\0".join(raw)).hexdigest() != expected:
        raise ValueError("Training documents changed during tokenization")
    return [d.decode("utf-8") for d in raw]


def prepare_prefixes(data, folder, manifest, sizes):
    import numpy as np
    from lab.corpus import encoder

    folder.mkdir(parents=True, exist_ok=True)
    bpe = json.loads((data / "bpe.json").read_text(encoding="utf8"))
    merges, pattern = bpe["merges"], bpe["pattern"]
    largest = len(merges) + 1
    original = np.load(data / f"train-{largest}.npy", allow_pickle=False)
    # The final vocabulary ID marks each document and is never an ordinary BPE token.
    docs = documents(original, largest, encoder(merges, pattern), manifest["train_sha256"])
    for f in ["bpe.json", "dev.txt", *(f"train-{v}.npy" for v in sizes)]:
        src, dst = data / f, folder / f
        if f in manifest["files"]:
            if not dst.is_symlink():
                dst.symlink_to(src.resolve())
            if dst.resolve() != src.resolve() or file_sha(dst) != manifest["files"][f]:
                raise ValueError(f"Unexpected original corpus file {dst}")
            continue
        size = int(f[6:-4])
        if not 256 < size < largest:
            raise ValueError(f"Invalid BPE prefix {size}")
        enc = encoder(merges[:size - 1], pattern)
        ids = array("H")
        for i in range(0, len(docs), 256):
            for doc in enc.encode_ordinary_batch(docs[i:i + 256], num_threads=4):
                ids.append(size - 1)
                ids.extend(doc)
        encoded = np.asarray(ids, dtype=np.uint16)
        documents(encoded, size, enc, manifest["train_sha256"])
        if dst.exists():
            if not np.array_equal(np.load(dst, allow_pickle=False), encoded):
                raise ValueError(f"Unexpected cached encoding {dst}")
        else:
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, encoded)
            tmp.replace(dst)
    return {f"train-{v}.npy": file_sha(folder / f"train-{v}.npy") for v in sizes}


def verify(row, cfg, sid, artifact, code_bytes):
    from lab.protocol import BYTE_LIMIT, identity

    if (row["spec_id"] != sid or row["config"] != cfg or row["seed"] != SEED
            or row["steps"] != 730 or row["tokens"] != 23_920_640
            or row["code_bytes"] != code_bytes
            or row["model_sha256"] != file_sha(artifact)
            or row["model_bytes"] != artifact.stat().st_size
            or row["artifact_bytes"] != row["model_bytes"] + code_bytes
            or row["checksum"] != identity({k: v for k, v in row.items() if k != "checksum"})):
        raise ValueError(f"Invalid saved record {artifact}")
    if row["artifact_bytes"] > BYTE_LIMIT and row["status"] == "oversize":
        return
    if (row["status"] != "ok" or row["artifact_bytes"] > BYTE_LIMIT
            or not math.isfinite(row["val_bpb"]) or row["val_bpb"] <= 0):
        raise ValueError(f"Invalid score {artifact}")


def execute(args, spec, data, plan, measure):
    from lab.protocol import identity, read, write

    domain, state = args.domain, args.state
    revision, _, expected, description = DOMAINS[domain]
    if len(plan) != expected or len({tuple(features(c)) for c in plan}) != expected:
        raise ValueError("Unexpected design")
    spec_path, sid = state / "spec.json", identity(spec)
    if spec_path.exists() and identity(read(spec_path)) != sid:
        raise ValueError("Experiment identity changed. Choose a new state directory.")
    if not spec_path.exists():
        write(spec_path, spec)
    rows, oversize, hashes = [], [], {}
    failures = new = 0
    for i, delta in enumerate(plan):
        cfg = spec["baseline"] | delta
        stem = f"{i:03d}"
        artifact = state / "artifacts" / f"{stem}.ptz"
        result = state / "rows" / f"{stem}.json"
        if result.exists():
            row = read(result)
        else:
            if args.max_new and new >= args.max_new:
                print("paused", domain, i, "/", expected, flush=True)
                return 75
            new += 1
            print("begin", domain, i, "/", expected, features(delta), flush=True)
            temp = artifact.with_suffix(".ptz.part")
            try:
                row = dict(measure(cfg, spec, data, temp), config=cfg, spec_id=sid, seed=SEED)
                row["checksum"] = identity(row)
                verify(row, cfg, sid, temp, 82189 if revision == PLUS else 78469)
                temp.replace(artifact)
                write(result, row)
            except Exception:
                failures += 1
                error = dict(time=datetime.now(timezone.utc).isoformat(), spec_id=sid, config=cfg,
                             job=os.environ.get("SLURM_JOB_ID"), error=traceback.format_exc())
                write(state / "failures" / f"{stem}-{time.time_ns()}.json", error)
                print("failed", domain, i, error["error"], flush=True)
                if failures >= 3:
                    raise
                continue
            print("end", domain, i, row["status"], row.get("val_bpb"), row["artifact_bytes"], flush=True)
        verify(row, cfg, sid, artifact, 82189 if revision == PLUS else 78469)
        hashes[result.name] = file_sha(result)
        if row["status"] == "oversize":
            oversize.append(features(delta))
        else:
            rows.append(dict(x=features(delta), y=row["val_bpb"], n=1))
    if failures or len(rows) < 40:
        raise ValueError(f"{domain} incomplete: {failures} failed, {len(rows)} valid")
    provenance = dict(revision=revision, sha256_lf=hashes, spec_id=sid, train_seeds=[SEED],
                      runs=expected, oversize=oversize, steps=730, target_tokens=23_920_640,
                      max_bytes=16_000_000, metric="development BPB", source_column="val_bpb",
                      selection="Independent RTX 4090 grid, all valid cells.", reduction="one training run per cell",
                      train_sha256=TRAIN_SHA, dev_sha256=DEV_SHA, gpu=spec["environment"]["device"])
    table = dict(domain=domain, axes=list(plan[0]), description=description, budget=20,
                 rows=sorted(rows, key=lambda r: r["x"]), provenance=provenance)
    target = args.outdir / f"{domain}.json"
    if target.exists() and read(target) != table:
        raise ValueError(f"Refusing to replace a different domain table at {target}")
    write(target, table)
    print("complete", domain, len(rows), "of", expected, file_sha(target), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=DOMAINS)
    p.add_argument("state", type=Path)
    p.add_argument("outdir", type=Path)
    p.add_argument("--max-new", type=int, default=0)
    args = p.parse_args()
    rev, track, _, _ = DOMAINS[args.domain]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != rev:
        raise ValueError(f"Train from the original checkout at {rev}")
    sys.path.insert(0, str(Path.cwd()))
    from research import experiment, measured

    args.outdir.mkdir(exist_ok=True, parents=True)
    for name in ("artifacts", "rows", "failures"):
        (args.state / name).mkdir(exist_ok=True, parents=True)
    with FileLock(args.state / "train.lock", timeout=0), FileLock(args.outdir / f".{args.domain}.lock", timeout=0):
        spec, data = experiment("team", track, SEED, "independent-grid", "no-proposer")
        manifest = spec["data"]
        if ("4090" not in spec["environment"]["device"] or manifest["train_sha256"] != TRAIN_SHA
                or manifest["files"]["dev.txt"] != DEV_SHA or manifest["files"]["bpe.json"] != BPE_SHA):
            raise ValueError("GPU or team corpus does not match the registered setup")
        plan = grid(args.domain, spec["allowed"])
        spec.update(training_revision=rev, grid=plan, driver_sha256=file_sha(Path(__file__)))
        if args.domain == "text4090":
            folder = args.state / "prefixes"
            sizes = sorted({d["vocab_size"] for d in plan})
            spec["expanded_train_files"] = prepare_prefixes(data, folder, manifest, sizes)
            data = folder
        return execute(args, spec, data, plan, measured)


if __name__ == "__main__":
    sys.exit(main())
