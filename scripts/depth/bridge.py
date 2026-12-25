"""Forward exactly one runner prompt to a private file bridge, or test on CPU."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def fixture(state):
    if state["profile"] != "smoke" or state["model"] != "fixture":
        raise ValueError("The deterministic fixture is restricted to smoke tests")
    key, values = next(iter(state["allowed_changes"].items()))
    proposal = dict(round=state["round"], change={key: values[0]},
                    hypothesis=key + " should alter the compression trade-off in this smoke test.",
                    prediction="similar_bpb")
    if "rule_choices" in state:
        proposal["rule"] = dict(if_kept="broaden", if_rejected="broaden")
    return proposal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mailbox", type=Path)
    mailbox = cli.parse_args().mailbox
    data = sys.stdin.buffer.read()
    state = json.loads(data.splitlines()[-1])
    if mailbox is None:
        print(json.dumps(fixture(state)))
        return
    arm = os.environ["DEPTH_ARM"]
    if arm not in ("fixed", "adaptive") or state["track"] not in ("depth", "depth_plus"):
        raise ValueError("Unexpected channel")
    name = f"{state['seed']}-{arm}-{state['round']:02d}"
    request = mailbox / (name + ".prompt")
    reply = request.with_suffix(".reply")
    if not request.exists():
        if reply.exists():
            raise ValueError("Stale reply without a prompt")
        tmp = request.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(request)
    if request.read_bytes() != data:
        raise ValueError("Different prompt in this mailbox. Use a fresh mailbox per pair.")
    deadline = time.monotonic() + 165
    while time.monotonic() < deadline:
        if reply.is_file():
            sys.stdout.buffer.write(reply.read_bytes())
            return
        time.sleep(0.5)
    sys.exit(75)


if __name__ == "__main__":
    main()
