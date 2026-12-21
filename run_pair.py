import argparse
import subprocess
import sys
from pathlib import Path

from lab.protocol import PROFILES, ROOT, SEEDS, TRACKS


def main():
    parser = argparse.ArgumentParser(description="Run both arms against a local model, stopping before confirmation")
    parser.add_argument("run", type=Path)
    parser.add_argument("--track", required=True, choices=TRACKS)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--agent", required=True, help="llama.cpp-<build> or CLI name@version")
    parser.add_argument("--model", required=True, help="Exact local model alias")
    parser.add_argument("--port", type=int, default=18421)
    parser.add_argument("--executable", help="Override the native CLI path")
    args = parser.parse_args()
    direct = args.agent.startswith("llama.cpp-")
    if direct and args.executable:
        parser.error("--executable is only for native CLIs")
    if not direct:
        from agents.native import HARNESSES

        name, _, version = args.agent.partition("@")
        if name not in HARNESSES or not version:
            parser.error(f"Use llama.cpp-<build> or name@version for one of {HARNESSES}")
    adapter = ROOT / "agents" / ("llama.py" if direct else "native.py")
    command = [sys.executable, "-B", str(adapter), "--port", str(args.port)]
    if args.executable:
        command.extend(["--executable", str(Path(args.executable).resolve(strict=True))])

    def execute(action, *argv):
        subprocess.run([sys.executable, "-B", ROOT / "research.py", action, args.run, *argv], check=True)

    execute("init", "--track", args.track, "--profile", args.profile, "--seed", str(args.seed),
            "--agent", args.agent, "--model", args.model)
    for arm in (("adaptive", "fixed") if args.seed % 2 else ("fixed", "adaptive")):
        execute("loop", arm, "--", *command)
    execute("summary")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
