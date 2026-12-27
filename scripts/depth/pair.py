"""Launch a development-only pair from the selected repository root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--track", choices=("depth", "depth_plus"), default="depth_plus")
    cli.add_argument("--profile", choices=("smoke", "team"), default="smoke")
    cli.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    cli.add_argument("--agent", help="Identifier of the actual proposal harness")
    cli.add_argument("--model", help="Identifier of the actual proposer")
    cli.add_argument("--mailbox", type=Path, help="Private directory for this pair only")
    args = cli.parse_args()
    if not Path("research.py").is_file():
        cli.error("Run from the repository root")
    if args.mailbox:
        if not args.agent or not args.model:
            cli.error("Specify both --agent and --model for the external proposer")
        args.mailbox = args.mailbox.resolve()
        args.mailbox.mkdir(parents=True, exist_ok=True, mode=0o700)
    elif args.profile != "smoke" or args.agent or args.model:
        cli.error("Only the smoke fixture can run without --mailbox")

    bridge = Path(__file__).resolve().with_name("bridge.py")
    command = [sys.executable, "-B", str(bridge)]
    if args.mailbox:
        command.extend(["--mailbox", str(args.mailbox)])

    def run(action, *extra, arm=""):
        env = dict(os.environ, DEPTH_ARM=arm, PYTHONUTF8="1")
        subprocess.run([sys.executable, "-B", "research.py", action, args.run, *extra],
                       env=env, check=True)

    run("init", "--track", args.track, "--profile", args.profile, "--seed", str(args.seed),
        "--agent", args.agent or "smoke-fixture", "--model", args.model or "fixture")
    for arm in (("adaptive", "fixed") if args.seed % 2 else ("fixed", "adaptive")):
        if (args.run / arm / "pending.json").is_file():
            run("resume", arm, arm=arm)
        run("loop", arm, "--", *command, arm=arm)
    run("summary")


if __name__ == "__main__":
    main()
