"""Run a CPU demonstration, train a full study, or launch new searches on recorded scores."""
import argparse
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements-research.txt"


def run(*cmd):
    print("+", subprocess.list2cmdline(list(map(str, cmd))), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def installed():
    if sys.version_info[:2] != (3, 12):
        return False
    try:
        for line in REQUIREMENTS.read_text().splitlines():
            name, pinned = line.split("==")
            if version(name).split("+")[0] != pinned:
                return False
    except PackageNotFoundError:
        return False
    return True


def setup(mode):
    if not (ROOT / "autoresearch/prepare.py").exists():
        run("git", "submodule", "update", "--init", "--recursive")
    if installed() and not (mode == "team" and version("torch").endswith("+cpu")):
        return
    if os.environ.get("GROUP15_RELAUNCHED"):
        raise SystemExit("The Python environment does not match requirements-research.txt.")
    if not shutil.which("uv"):
        raise SystemExit("Install uv or activate Python 3.12 with requirements-research.txt.")
    backend = "cu128" if mode == "team" else "cpu"
    env = ROOT / ".cache" / ("run-" + backend)
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.is_file():
        run("uv", "venv", "--python", "3.12", env)
    run("uv", "pip", "install", "--python", py, "--torch-backend", backend, "-r", REQUIREMENTS)
    os.environ["GROUP15_RELAUNCHED"] = "1"
    raise SystemExit(subprocess.call([py, __file__, *sys.argv[1:]]))


@contextmanager
def proposer(model, server, port, cpu):
    if model is None:
        yield
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    cmd = [server, "--model", model, "--alias", "qwen3-4b", "--host", "127.0.0.1",
           "--port", str(port), "--parallel", "1", "--ctx-size", "8192", "--seed", "5120",
           "--offline", "--no-webui"]
    if cpu:
        cmd += ["--n-gpu-layers", "0"]
    proc = subprocess.Popen(cmd, cwd=ROOT)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise SystemExit("llama-server exited during startup.")
            conn = HTTPConnection("127.0.0.1", port, timeout=2)
            try:
                conn.request("GET", "/health")
                if conn.getresponse().status == 200:
                    break
            except (OSError, HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(0.5)
        else:
            raise SystemExit("llama-server did not become ready in 180 seconds.")
        yield
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["demo", "team", "search"], default="demo",
                        help="demo: CPU training, team: full GPU training, search: published scores")
    parser.add_argument("--study", choices=["optimizer", "blocks72", "blocks", "text", "depth"])
    parser.add_argument("--model", type=Path, help="Local Qwen3-4B-Instruct-2507 Q4_K_M GGUF")
    parser.add_argument("--server", default="llama-server", help="llama.cpp server executable")
    parser.add_argument("--port", type=int, default=18931)
    parser.add_argument("--seeds", help="Override the search seeds, e.g. 5120 or 5120:5130")
    parser.add_argument("--run", type=Path, help="Directory for outputs and resumable checkpoints")
    parser.add_argument("--source-dir", type=Path, help="Directory with both ClimbMix shards for team")
    args = parser.parse_args()
    demo = args.mode == "demo"
    study = args.study or ("depth" if demo else "optimizer")
    if demo and study != "depth":
        parser.error("The CPU demo uses depth. Choose team or search for other studies.")
    if args.source_dir and args.mode != "team":
        parser.error("--source-dir is only used for team training.")
    if not demo and not args.model:
        parser.error("Supply --model /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf for agent searches.")
    if args.model:
        if not 1 <= args.port <= 65535:
            parser.error("Use a server port between 1 and 65535.")
        args.model = args.model.resolve()
        server = shutil.which(args.server)
        if not server or not args.model.is_file():
            parser.error("Check the --model file and install llama-server or specify --server.")
        args.server = str(Path(server).resolve())
    setup(args.mode)
    from experiment import STUDIES, grid, run_dir, seeds
    from lab.protocol import read

    if args.seeds is not None:
        try:
            seeds(args.seeds)
        except (ValueError, TypeError):
            parser.error("Use distinct seeds, e.g. 5120 or 5120:5130.")
    label = args.mode + "-" + study + ("-agent" if demo and args.model else "")
    root = run_dir(args.run or ROOT / "runs" / label)
    if args.mode != "search" and (root / "training.json").exists():
        saved = read(root / "training.json")
        if saved["domain"] != study or saved["profile"] != ("smoke" if demo else "team"):
            parser.error("This directory contains a different training run. Choose another --run.")
    if demo:
        print("CPU demo: 9 weight-sharing designs, 8 updates each, training seed 42.", flush=True)
        grid.train_grid(study, dict(STUDIES[study], seeds=[42]), "smoke", root)
    elif args.mode == "team":
        run(sys.executable, "-c", "from lab.trainer import training_device; training_device('team')")
        source = args.source_dir or Path.home() / ".cache/autoresearch/data"
        shard = (source / "shard_06542.parquet").resolve()
        prep = ["--source-dir", args.source_dir.resolve()] if args.source_dir else []
        run(sys.executable, "research.py", "prepare", "--profile", "team", *prep)
        if not shard.is_file():
            parser.error("Missing validation shard. Supply --source-dir with the two ClimbMix shards.")
        run(sys.executable, "experiment.py", "train", study, "--profile", "team", "--run", root)
    protocols = ["rules", "program"] if study in ("optimizer", "blocks72") else ["program"]
    with proposer(args.model, args.server, args.port, demo):
        for protocol in protocols:
            default = "5120:5130" if protocol == "rules" else "5120"
            options = ["--published"] if args.mode == "search" else []
            if not args.model:
                options.extend(["--arms", "uniform,gp"])
            run(sys.executable, "experiment.py", protocol, study, "--run", root,
                "--seeds", args.seeds or default, "--port", str(args.port), *options)
    for protocol in protocols:
        if args.mode != "search":
            extra = ["--shard", shard] if not demo else []
            run(sys.executable, "experiment.py", "score", "--run", root, "--protocol", protocol, *extra)
        result = root / protocol / "summary.json"
        print(result)
        for arm, scores in read(result).items():
            if "validation" in scores:
                print(f"  {arm:12s} validation BPB {scores['validation']:.6f}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
