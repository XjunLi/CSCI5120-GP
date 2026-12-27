"""Audit the published scores and replay recorded decisions offline."""

import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.replay import blocks, check_rsi, optimizers, programs, training
from scripts.replay.common import ROOT


def run_script(path):
    sys.stdout.flush()
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / path)], cwd=ROOT, check=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE to enable validation.")
    training.pilot()
    training.training()
    check_rsi.main()
    run_script("scripts/optimizer_harness/replay.py")
    optimizers.verify_optimizer_scores()
    optimizers.optimizer()
    blocks.architecture(blocks.training())
    programs.policies()
    sys.stdout.flush()
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "adapters/pilots/pilot.py"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    print("Replayed five DeepSeek and Astra searches from recorded replies.")
    print("Offline replay passed. No training jobs or model calls were made.")


if __name__ == "__main__":
    main()
