"""Prepare pinned, checksum-verified data and a CPU-only llama.cpp proposer."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filelock import FileLock
from lab.corpus import corpus, encoder
from lab.protocol import PROFILES, ROOT, identity, read, source_hashes

CACHE = ROOT / ".cache" / "text"
DATA_REV = "915333b4f8b8684f39aeaafea600fea6f43fb703"
DATA_URL = f"https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/{DATA_REV}"
SHARDS = {"shard_00000.parquet": "054ddbd98abf30d773c54de578fc9d579bafeb6c14e04e97bd36aa90e825bf9b",
          "shard_06542.parquet": "769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94"}
TRAIN_HASH = "16835a41f8b1beae9636e89172fb8d9da96937853f19fec7c97444e2df51389a"
MODELS = {
    "7b": (
        "qwen2.5-7b-instruct-q4_k_m-dfce12e3",
        "Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f",
        {
            "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf":
                "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
            "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf":
                "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
        },
    ),
    "1.5b": (
        "qwen2.5-1.5b-instruct-q4_k_m-6a1a2eb6",
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9",
        {"qwen2.5-1.5b-instruct-q4_k_m.gguf": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"},
    ),
}
DEFAULT = "7b"
BUILD = "b12359"
RELEASES = {
    ("Linux", "x86_64"): ("ubuntu-x64", "0bc1f091e8916102b6d8f2cf944233a620e90a0f856c72d0ce41150c65c2e72e"),
    ("Linux", "aarch64"): ("ubuntu-arm64", "dc7aa17a67884619b7223870aca9fd6addbc01717713b04a714add1c31137359"),
    ("Darwin", "arm64"): ("macos-arm64", "82b00abc740160e1b9980e6cc79c117345fa34af058c80e6c0a69aa8ddccde75"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or wrong SHA256 for {path}. Expected {expected}")


def download(url, dest, expected):
    import requests

    if dest.exists():
        verify(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            print(f"Downloading {dest.name} (attempt {attempt + 1})", flush=True)
            offset = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, timeout=(20, 120), stream=True, headers=headers) as response:
                if response.status_code == 416 and offset:
                    if sha(tmp) == expected:
                        tmp.replace(dest)
                        return
                    tmp.unlink()
                response.raise_for_status()
                partial = response.status_code == 206
                if partial and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected range")
                with tmp.open("ab" if partial else "wb") as out:
                    for i, data in enumerate(response.iter_content(2**20), 1):
                        out.write(data)
                        if i % 256 == 0:
                            print(f"{dest.name} {out.tell() / 2**20:.0f} MiB", flush=True)
            if sha(tmp) != expected:
                tmp.unlink()
                raise ValueError("Checksum mismatch")
            tmp.replace(dest)
            return
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Download failed for {url} ({type(exc).__name__}). "
                                   f"Place verified file in {dest} and retry.") from None
            time.sleep(2 ** (attempt + 1))


def prepare_server(size):
    target = RELEASES.get((platform.system(), platform.machine()))
    if target is None:
        raise ValueError("No CPU release for this platform. Use --external with a team llama-server.")
    label, expected = target
    name = f"llama-{BUILD}-bin-{label}.tar.gz"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{name}"
    download(url, CACHE / name, expected)
    base = CACHE / f"llama-{BUILD}"
    binary = base / "llama-server"
    if not base.exists():
        with tempfile.TemporaryDirectory(dir=CACHE) as stage:
            with tarfile.open(CACHE / name) as archive:
                archive.extractall(stage, filter="data")
            files = list(Path(stage).rglob("llama-server"))
            if len(files) != 1:
                raise ValueError("Unexpected llama.cpp archive layout")
            files[0].parent.rename(base)
    check_server(binary)
    _, repo, files = MODELS[size]
    for name, expected in files.items():
        download(f"https://huggingface.co/{repo}/{name}", CACHE / name, expected)


def check_server(binary):
    result = subprocess.run([str(binary), "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, text=True, timeout=30)
    if result.returncode or "12359" not in result.stdout:
        raise ValueError(f"Cannot run {binary} ({BUILD}). {result.stdout}\n"
                         "Use a compatible host or --external with your team server.")
    print(result.stdout.strip(), flush=True)


def statistics(profile, dest):
    import numpy as np

    data, manifest = corpus(profile)
    if profile == "team" and manifest["train_sha256"] != TRAIN_HASH:
        raise ValueError("Training corpus differs from the registered ClimbMix subset. Check source and manifest.")
    bpe = read(data / "bpe.json")
    dev = (data / "dev.txt").read_bytes()
    spec = PROFILES[profile]
    rows = []
    for v in spec["vocabularies"]:
        n = len(np.load(data / f"train-{v}.npy", mmap_mode="r", allow_pickle=False))
        enc = encoder(bpe["merges"][:v - 1], bpe["pattern"])
        ids = enc.encode_ordinary(dev.decode())
        if enc.decode_bytes(ids) != dev:
            raise ValueError(f"Development split round trip failed at vocabulary {v}")
        rows.append(dict(vocab_size=v, train_tokens_with_bos=n,
                         target_budget_over_corpus=round(spec["steps"] * spec["batch_tokens"] / n, 6),
                         dev_bytes=len(dev), dev_tokens=len(ids), dev_bytes_per_token=round(len(dev)/len(ids), 6)))
    if profile == "team" and rows[-1]["train_tokens_with_bos"] != 7_966_391:
        raise ValueError("The reference 8192 tokenizer does not match TEAM_RUNBOOK.md.")
    with dest.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{profile} manifest ID {identity(manifest)} • {dest}", flush=True)
    return identity(manifest)


def prepare(profile, shards, external, size):
    source_hashes()
    CACHE.mkdir(exist_ok=True, parents=True)
    with FileLock(str(CACHE / "prepare.lock"), timeout=0):
        command = [sys.executable, "-B", "research.py", "prepare", "--profile", profile]
        if profile == "team" and (shards or not (ROOT / "data/research-team").exists()):
            folder = Path(shards).resolve() if shards else CACHE / "shards"
            for name, expected in SHARDS.items():
                if shards:
                    verify(folder / name, expected)
                else:
                    download(f"{DATA_URL}/{name}", folder / name, expected)
            command += ["--source-dir", str(folder)]
        subprocess.run(command, cwd=ROOT, check=True)
        statistics(profile, CACHE / f"tokenizers-{profile}.csv")
        if not external:
            prepare_server(size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="team")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--external", action="store_true", help="Skip local model and server installation")
    parser.add_argument("--size", choices=MODELS, default=DEFAULT)
    opt = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    prepare(opt.profile, opt.source_dir, opt.external, opt.size)
