import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import sharing
from .settings import CONFIG_FILES, SETTINGS, SHARED

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "autoresearch"
REVISION = "228791fb499afffb54b46200aca536f79142f117"
PINNED = {
    "train.py": "2954175f4ac42ad65164aef40910ef953789abcd05a5cc886ac9ba5a00814414",
    "prepare.py": "4f2ba9cbb8ba8c4a3d35be405a913e2f3be3af9aea103ed52ef7b2a662058150",
}
PROFILES = SHARED["profiles"]
SEEDS = tuple(SHARED["seeds"])
ROUNDS = SHARED["rounds"]
BYTE_LIMIT = SHARED["byte_limit"]
TRACKS = {
    "depth": sharing.DEPTH,
    "depth_plus": sharing.SPACE,
    "optimizer": SETTINGS["optimizer"]["axes"],
    "blocks": SETTINGS["blocks"]["axes"],
    "text": {},
}


def allowed(track, profile):
    if track == "text":
        return {k: PROFILES[profile][name] for k, name in SETTINGS[track]["profile_axes"].items()}
    if track == "blocks_wide":
        return SETTINGS[track]["axes"]
    return TRACKS[track]


def baseline(profile, track=None):
    spec = PROFILES[profile]
    config = dict(SHARED["baseline"], vocab_size=spec["vocabularies"][-1], context=spec["eval_context"])
    if track is not None:
        config.update(SETTINGS[track].get("baseline", {}))
    return config


def training_config(track, profile, overrides=None):
    """Resolve a sample or apply explicit edits to the baseline, never to the sample."""
    axes = allowed(track, profile)
    if overrides is None:
        sample = SETTINGS[track]["sample"]
        overrides = sample[profile] if track == "text" else sample
    config = baseline(profile, track)
    for name, value in overrides.items():
        if name not in axes:
            raise ValueError(f"{name} is not an editable field for {track}")
        for choice in axes[name]:
            if type(value) is type(choice) and value == choice:
                config[name] = choice
                break
        else:
            raise ValueError(f"Invalid {name}={value!r}. Choose from {axes[name]}")
    if track == "depth_plus" and not sharing.canonical(config):
        raise ValueError("Invalid or redundant depth-sharing configuration")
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
             *sorted((ROOT / "agents").glob("*.py")), *sorted((ROOT / "lab").glob("*.py")),
             *CONFIG_FILES]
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
