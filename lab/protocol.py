import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import sharing

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "autoresearch"
REVISION = "228791fb499afffb54b46200aca536f79142f117"
PINNED = {
    "train.py": "2954175f4ac42ad65164aef40910ef953789abcd05a5cc886ac9ba5a00814414",
    "prepare.py": "4f2ba9cbb8ba8c4a3d35be405a913e2f3be3af9aea103ed52ef7b2a662058150",
}
PROFILES = {
    "smoke": dict(steps=8, width=64, eval_context=64, batch_tokens=256,
                  micro_tokens=128, contexts=[16, 32, 64, 128], vocabularies=[288, 320, 352, 384, 416]),
    # ceil(3 * 7_966_391 / 32_768) on the reference 8192-vocabulary corpus.
    # Lock once for all arms and tracks, including alternative vocabularies.
    "team": dict(steps=730, width=256, eval_context=1024, batch_tokens=32768,
                 micro_tokens=4096, contexts=[256, 512, 1024, 2048], vocabularies=[2048, 3072, 4096, 6144, 8192]),
}
SEEDS = (42, 43, 44)
ROUNDS = 6
BYTE_LIMIT = 16_000_000
TRACKS = {
    "depth": sharing.DEPTH,
    "depth_plus": sharing.SPACE,
    "optimizer": {
        "optimizer": ["muon_adamw", "adamw"],
        "matrix_lr_scale": [0.5, 0.75, 1.0, 1.25, 1.5],
        "weight_decay": [0.0, 0.1, 0.2],
        "warmdown": [0.25, 0.5, 0.75],
    },
    "blocks": {
        "kv_heads": [1, 2, 4],
        "window_pattern": ["L", "SL", "SSSL", "SSSSLL"],
        "mlp": ["relu2", "gelu", "swiglu"],
        "value_gate": ["learned", "constant"],
    },
    "text": {},
}


def allowed(track, profile):
    if track == "text":
        spec = PROFILES[profile]
        return {"vocab_size": spec["vocabularies"], "context": spec["contexts"]}
    return TRACKS[track]


def baseline(profile, track=None):
    spec = PROFILES[profile]
    config = dict(unique_layers=6, repeats=1, optimizer="muon_adamw", matrix_lr_scale=1.0,
                weight_decay=0.2, warmdown=0.5, kv_heads=2, window_pattern="SSSL",
                mlp="relu2", value_gate="learned", vocab_size=spec["vocabularies"][-1],
                context=spec["eval_context"])
    if track == "depth_plus":
        # Start with real recurrence so all six axes have a first-round intervention.
        config.update(unique_layers=4, repeats=2, **sharing.DEFAULTS)
    return config


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(obj):
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def source(name):
    path = UPSTREAM / name
    if not path.is_file():
        raise ValueError("Run git submodule update --init --recursive first")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if name in PINNED and digest(data) != PINNED[name]:
        raise ValueError(f"Unexpected upstream {name}. Restore the pinned submodule.")
    return data


def source_hashes():
    paths = [ROOT / "research.py", ROOT / "program.md",
             *sorted((ROOT / "agents").glob("*.py")), *sorted((ROOT / "lab").glob("*.py"))]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths}
    for name in PINNED:
        hashes["autoresearch/" + name] = digest(source(name))
    return hashes


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)
