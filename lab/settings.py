"""Shared training settings and the design axes used by each experiment."""
import json
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "training"
TRAINING_TRACKS = ("depth", "depth_plus", "text", "blocks", "blocks_wide", "optimizer", "optimizer_grid")
CONFIG_FILES = tuple(CONFIG_DIR / f"{name}.json" for name in ("shared", *TRAINING_TRACKS))
SETTINGS = {p.stem: json.loads(p.read_text(encoding="utf-8-sig")) for p in CONFIG_FILES}
SHARED = SETTINGS["shared"]


def track_name(value):
    if value in TRAINING_TRACKS:
        return value
    path = Path(value).resolve()
    if path.stem not in TRAINING_TRACKS or path != CONFIG_DIR / f"{path.stem}.json":
        raise ValueError(f"Choose a training config under {CONFIG_DIR}")
    return path.stem
