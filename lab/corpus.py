from array import array
from itertools import islice
from pathlib import Path
import shutil
import tempfile

from filelock import FileLock

from .protocol import PROFILES, ROOT, digest, read, source, write


def documents(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if text:
                yield text


def prefix(stream, chars):
    chunks = []
    remaining = chars
    for text in stream:
        part = text[:min(remaining, 10000)]
        chunks.append(part)
        remaining -= len(part)
        if not remaining:
            return chunks
    raise ValueError("Source shard too short for the registered split")


def splits(profile, upstream, source_dir):
    if profile == "smoke":
        train = source("README.md").decode().splitlines()
        text = source("program.md").decode()
        return train, text[:1500], text[-1500:]

    data = source_dir or Path(upstream.DATA_DIR)
    if source_dir is None:
        data.mkdir(parents=True, exist_ok=True)
        for index in [0, upstream.VAL_SHARD]:
            if not upstream.download_single_shard(index):
                raise RuntimeError(f"Failed to download ClimbMix shard {index}")
    train_path = data / "shard_00000.parquet"
    val_path = data / upstream.VAL_FILENAME
    if train_path.samefile(val_path):
        raise ValueError("Validation shard must be separate")
    train = prefix(documents(train_path), 32_000_000)
    held = documents(val_path)
    dev = "\n".join(prefix(held, 131072))
    test = "\n".join(prefix(held, 131072))
    return train, dev, test


def encoder(merges, pattern):
    import tiktoken

    ranks = {bytes.fromhex(token): i for i, token in enumerate(merges)}
    return tiktoken.Encoding(name=f"team-bpe-{len(ranks)}", pat_str=pattern,
                             mergeable_ranks=ranks, special_tokens={})


def prepare(profile, folder, source_dir=None):
    import rustbpe
    import numpy as np

    source("prepare.py")
    from autoresearch import prepare as upstream

    train, dev, test = splits(profile, upstream, source_dir)
    if not dev or not test or dev == test:
        raise ValueError("Invalid evaluation splits")
    sizes = PROFILES[profile]["vocabularies"]
    tokenizer = rustbpe.Tokenizer()
    tokenizer.train_from_iterator(iter(train), sizes[-1] - 1, pattern=upstream.SPLIT_PATTERN)
    ranks = sorted(tokenizer.get_mergeable_ranks(), key=lambda pair: pair[1])
    if [n for _, n in ranks] != list(range(sizes[-1] - 1)):
        raise ValueError("Incomplete BPE vocabulary")
    tokens = [bytes(token).hex() for token, _ in ranks]
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="building-", dir=folder.parent))
    try:
        write(stage / "bpe.json", {"pattern": tokenizer.get_pattern(), "merges": tokens})
        for size in sizes:
            enc = encoder(tokens[:size-1], tokenizer.get_pattern())
            ids = array("H")
            stream = iter(train)
            while batch := list(islice(stream, 256)):
                for doc in enc.encode_ordinary_batch(batch, num_threads=4):
                    ids.append(size - 1)
                    ids.extend(doc)
            np.save(stage / f"train-{size}.npy", np.asarray(ids, dtype=np.uint16))
        (stage / "dev.txt").write_bytes(dev.encode())
        (stage / "confirm.txt").write_bytes(test.encode())
        manifest = {"profile": profile, "source": "ClimbMix shards 00000/06542" if profile == "team"
                    else "upstream README/program, local smoke only",
                    "train_sha256": digest("\0".join(train).encode()),
                    "files": {p.name: digest(p.read_bytes()) for p in sorted(stage.iterdir())}}
        write(stage / "manifest.json", manifest)
        stage.rename(folder)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def corpus(profile):
    folder = ROOT / "data" / ("research-" + profile)
    if not folder.exists() and profile == "smoke":
        folder.parent.mkdir(exist_ok=True, parents=True)
        with FileLock(str(folder) + ".lock", timeout=60):
            if not folder.exists():
                prepare(profile, folder)
    if not (folder / "manifest.json").is_file():
        raise ValueError("Run research.py prepare --profile team on the training host first")
    manifest = read(folder / "manifest.json")
    if manifest["profile"] != profile:
        raise ValueError("Data profile mismatch")
    for name, sha in manifest["files"].items():
        if digest((folder / name).read_bytes()) != sha:
            raise ValueError(f"Changed data file: {name}")
    return folder, manifest
