"""Drive the unmodified research.py through complete, independent text pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filelock import FileLock
from lab.protocol import ROOT, ROUNDS, SEEDS, identity, read, source_hashes, write
from research import ARMS, records_for, summary
from text_lab import resources as res
from text_lab.report import generate

PY = sys.executable
STOP = threading.Event()
GPUS = ("2", "3")


def log(*msg):
    print(dt.datetime.now().astimezone().isoformat(timespec="seconds"), *msg, flush=True)


def gpu_devices():
    """Resolve physical nvidia-smi indices to UUIDs, respecting pre-existing restrictions."""
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,driver_version",
                                    "--format=csv,noheader,nounits"], text=True, timeout=20)
    inventory = {row[0]: row[1:] for row in csv.reader(info.splitlines(), skipinitialspace=True)}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = {}
    for number in GPUS:
        if number not in inventory:
            raise ValueError(f"Physical GPU {number} missing. Check your allocation.")
        uuid, name, used, driver = inventory[number]
        if visible is not None and not {uuid, number}.intersection(visible.split(",")):
            raise ValueError(f"GPU {number} is outside CUDA_VISIBLE_DEVICES. Check your allocation.")
        if int(used) > 1024:
            raise ValueError(f"GPU {number} already uses {used} MiB. Check nvidia-smi before retrying.")
        if not uuid.startswith("GPU-") or uuid in devices.values():
            raise ValueError("Expected two distinct whole GPUs")
        log(f"GPU {number} {uuid} {name}, driver {driver}, {used} MiB used")
        devices[number] = uuid
    if len({inventory[k][1] for k in devices}) != 1:
        raise ValueError("Team report requires GPUs of the same model.")
    probe = ("import torch; from lab.trainer import training_device; d=training_device('team'); "
             "assert torch.cuda.is_bf16_supported(including_emulation=False); "
             "x=torch.ones((16,16),device=d,dtype=torch.bfloat16); assert (x@x)[0,0].item()==16; "
             "print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)")
    for uuid in devices.values():
        subprocess.run([PY, "-B", "-c", probe], cwd=ROOT, check=True, timeout=90, env=worker_env(uuid))
    return devices


def worker_env(uuid):
    return {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid,
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}


def terminate(proc):
    if proc.poll() is None:
        try:
            if os.name == 'nt':
                proc.terminate()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()


def check_time(end):
    if STOP.is_set() or time.monotonic() >= end:
        raise InterruptedError("Stopped or time limit reached. Repeat the search command to resume.")


@contextmanager
def proposer(plan, root, end):
    port = plan["port"]
    log_path = root / "server.log"
    proc = None
    client = build_opener(ProxyHandler({}))
    try:
        if not plan["external"]:
            binary = res.CACHE / f"llama-{res.BUILD}" / "llama-server"
            model = res.CACHE / next(iter(plan["model_sha256"]))
            for filename, expected in plan["model_sha256"].items():
                res.verify(res.CACHE / filename, expected)
            res.check_server(binary)
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
            command = [str(binary), "--model", str(model), "--alias", plan["model"],
                       "--host", "127.0.0.1", "--port", str(port), "--n-gpu-layers", "0",
                       "--device", "none", "--ctx-size", "16384", "--parallel", "1", "--threads", "4",
                       "--temp", "0", "--seed", "42", "--offline", "--no-webui"]
            with log_path.open("ab") as out:
                proc = subprocess.Popen(command, start_new_session=True, env=worker_env(""),
                                        stdout=out, stderr=subprocess.STDOUT)
        until = time.monotonic() + (120 if proc else 10)
        while time.monotonic() < until:
            check_time(end)
            if proc and proc.poll() is not None:
                raise RuntimeError(f"llama-server exited. See {log_path}")
            try:
                with client.open(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                    ids = {m["id"] for m in json.load(r)["data"]}
                if plan["model"] not in ids:
                    raise ValueError(f"Wrong model alias. Loaded {ids}")
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"Cannot reach llama-server on 127.0.0.1:{port}. See {log_path}")
        log("Proposer ready", plan["model"], plan["agent"])
        yield
    finally:
        if proc:
            terminate(proc)


def invoke(root, seed, gpu, uuid, end, action, *args):
    check_time(end)
    run = root / f"seed-{seed}"
    cmd = [PY, "-B", str(ROOT / "research.py"), action, str(run), *args]
    logfile = root / f"seed-{seed}.log"
    label = f"{gpu} seed {seed} {action} {args[0] if action in ('loop','resume') else ''}"
    log(label)
    with logfile.open("a", encoding="utf-8") as out:
        print(f"\n--- {dt.datetime.now().isoformat()} {label} ---", file=out, flush=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=worker_env(uuid), stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                check_time(end)
                STOP.wait(0.4)
            if proc.returncode:
                tail = logfile.read_text(errors="replace").splitlines()[-2:]
                raise RuntimeError(f"{label} exited {proc.returncode}, see {logfile}\n" + "\n".join(tail))
        finally:
            terminate(proc)


def order(seed):
    return tuple(reversed(ARMS)) if seed % 2 else ARMS


def has_pending(folder, completed):
    pending = folder / "pending.json"
    try:
        return read(pending)["round"] > completed
    except FileNotFoundError:
        # "status" can race with research.py after its atomic trial write.
        return False


def collect(run):
    base = read(run / "baseline.json")
    spec = read(run / "spec.json")
    if base["spec_id"] != identity(spec) or spec["track"] != "text":
        raise ValueError(f"Inconsistent experiment in {run}")
    return summary(run, spec, None, base, False)


def pair(root, plan, seed, gpu, uuid, end, confirm=False):
    run = root / f"seed-{seed}"

    def call(action, *args):
        invoke(root, seed, gpu, uuid, end, action, *args)

    if confirm:
        call("confirm")
        return
    call("init", "--track", "text", "--profile", plan["profile"], "--seed", str(seed),
         "--agent", plan["agent"], "--model", plan["model"])
    base = read(run / "baseline.json")
    seconds = base["elapsed_seconds"]
    log(f"seed {seed} baseline {base['val_bpb']:.6f} BPB, {seconds:.1f}s incl. export/eval, "
        f"13 × baseline ≈ {seconds*13/60:.1f} min before proposals and process overhead")
    mode = run / "input.json"
    if mode.exists() and read(mode) != {"mode": "loop", "command_sha256": identity(plan["command"])}:
        raise ValueError("Proposal command changed. Keep the same directory, interpreter and port.")
    for arm in order(seed):
        folder = run / arm
        done = len(records_for(folder, base))
        if has_pending(folder, done):
            call("resume", arm)
            done = len(records_for(folder, base))
        if done < ROUNDS or (folder / "pending.json").exists():
            call("loop", arm, "--", *plan["command"])
        rows = records_for(folder, base)
        if len(rows) != ROUNDS:
            raise ValueError(f"Incomplete {arm} for {seed}")
        log(f"seed {seed} {arm} finished, {sum(r['status'] != 'ok' for r in rows)} invalid/failed")
    write(root / f"dev-{seed}.json", collect(run))


def dispatch(root, plan, devices, end, confirm):
    jobs = queue.Queue()
    for seed in plan["seeds"]:
        jobs.put(seed)

    def worker(number, uuid):
        try:
            while True:
                try:
                    seed = jobs.get_nowait()
                except queue.Empty:
                    return
                pair(root, plan, seed, number, uuid, end, confirm)
        except BaseException:
            STOP.set()
            raise

    errors = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, *args) for args in devices.items()]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(error)
    if errors:
        raise next((e for e in errors if not isinstance(e, InterruptedError)), errors[0])


def freeze(root, plan):
    # Validate and lock every pair before opening the first confirmation split.
    outputs = {}
    for seed in plan["seeds"]:
        run = root / f"seed-{seed}"
        if not (run / "baseline.json").exists():
            raise ValueError(f"Missing baseline for seed {seed}")
        result = collect(run)
        if any(result[k] != plan[k] for k in ("agent", "model", "profile")) or result["seed"] != seed:
            raise ValueError(f"Seed {seed} does not match this plan")
        if "dev_fixed_minus_adaptive" not in result:
            raise ValueError(f"Complete both arms of seed {seed} before confirmation")
        lock = run / "winners.json"
        if lock.exists() and read(lock) != result:
            raise ValueError(f"Existing winner lock changed for seed {seed}")
        outputs[lock] = result
    for lock, result in outputs.items():
        if not lock.exists():
            write(lock, result)


def new_plan(args):
    smoke = args.action == "smoke"
    profile = "smoke" if smoke else "team"
    seeds = args.seeds or ([42] if smoke else list(SEEDS))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seed")
    if args.external:
        if not (args.agent and args.agent.startswith("llama.cpp-") and args.model):
            raise ValueError("--external needs --agent llama.cpp-BUILD --model ALIAS")
    elif args.agent or args.model:
        raise ValueError("Use --external when supplying your own agent/model")
    if not 0 < args.port < 65536:
        raise ValueError("Invalid port")
    data_id = identity(res.corpus(profile)[1])
    alias, _, model_files = res.MODELS[args.size]
    return dict(profile=profile, seeds=seeds, external=args.external, port=args.port,
                model=args.model or alias, model_sha256=None if args.external else model_files,
                agent=args.agent or "llama.cpp-" + res.BUILD, data_id=data_id, sources=source_hashes(),
                command=[PY, "-B", str(ROOT / "agents/llama.py"), "--port", str(args.port)])


def execute(args, root):
    confirm = args.action == "confirm"
    plan_file = root / "plan.json"
    with FileLock(str(root / "queue.lock"), timeout=0):
        if confirm:
            if not args.frozen:
                raise ValueError("Confirm only after the team has frozen all choices. Then pass --frozen.")
            plan = read(plan_file)
            if (plan["sources"] != source_hashes() or
                    plan["data_id"] != identity(res.corpus(plan["profile"])[1])):
                raise ValueError("Changed code or data")
        else:
            plan = new_plan(args)
            if plan_file.exists() and read(plan_file) != plan:
                raise ValueError("Plan changed. Use the original settings or a fresh --name.")
            if any(root.glob("seed-*/winners.json")):
                raise ValueError("Winners already locked. Use report or confirm --frozen.")
            if not plan_file.exists() and any(root.glob("seed-*/spec.json")):
                raise ValueError("Existing experiments without a plan. Use a fresh --name.")
            res.statistics(plan["profile"], root / "tokenizers.csv")
            if not plan_file.exists():
                write(plan_file, plan)
        t0 = time.monotonic()
        end = t0 + args.hours * 3600
        state = dict(pid=os.getpid(), operation=args.action, status="running", hours=args.hours,
                     started=dt.datetime.now().astimezone().isoformat(timespec="seconds"))
        write(root / "state.json", state)
        log("Budget", args.hours, "hours, seeds", plan["seeds"], "profile", plan["profile"])
        try:
            lock_name = "cpu" if plan["profile"] == "smoke" else "gpu23"
            with FileLock(str(ROOT / "runs" / (lock_name + ".lock")), timeout=0):
                devices = {"cpu": ""} if plan["profile"] == "smoke" else gpu_devices()
                state["devices"] = devices
                write(root / "state.json", state)
                if confirm:
                    generate(root)
                    freeze(root, plan)
                    dispatch(root, plan, devices, end, True)
                else:
                    with proposer(plan, root, end):
                        dispatch(root, plan, devices, end, False)
            state["status"] = "confirmed" if confirm else "search_finished"
        except BaseException as exc:
            state.update(status="paused" if isinstance(exc, InterruptedError) else "error", reason=str(exc))
            raise
        finally:
            state["elapsed_seconds"] = round(time.monotonic() - t0, 2)
            state["ended"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
            write(root / "state.json", state)
            with (root / "sessions.jsonl").open("a") as history:
                print(json.dumps(state, ensure_ascii=False), file=history)
            log(state["status"], "in", state["elapsed_seconds"], "seconds")
            log("Report", generate(root))
        if not confirm:
            log("Search complete. No confirmation scores accessed. Review report/README.md.")


def status(root):
    if (root / "state.json").exists():
        state = read(root / "state.json")
        print(json.dumps(state, ensure_ascii=False, indent=2))
        if state["status"] == "running":
            start = dt.datetime.fromisoformat(state["started"])
            elapsed = (dt.datetime.now().astimezone() - start).total_seconds()
            remaining = max(state["hours"] * 3600 - elapsed, 0)
            print(f"Elapsed {elapsed/60:.1f} min, remaining budget {remaining/60:.1f} min")
    if not (root / "plan.json").is_file():
        print("Plan not ready. Check", root / "queue.log")
        return
    for seed in read(root / "plan.json")["seeds"]:
        run = root / f"seed-{seed}"
        if not (run / "baseline.json").exists():
            print(seed, "baseline running or queued" if run.exists() else "queued")
            continue
        summary_dev = collect(run)
        base = read(run / "baseline.json")
        print(seed, f"baseline {summary_dev['baseline_bpb']:.6f} BPB, {base['elapsed_seconds']:.1f}s, "
              f"{base['steps']} updates, {base['tokens']:,} targets")
        for arm in order(seed):
            row = summary_dev[arm]
            pending = has_pending(run / arm, row["attempts"])
            print(f"  {arm:<9} {row['attempts']}/{ROUNDS} best={row['val_bpb']:.6f} "
                  f"vocab={row['config']['vocab_size']} ctx={row['config']['context']} "
                  f"train={row['training_seconds']:.1f}s agent={row['agent_seconds']:.1f}s "
                  f"invalid/failed={row['invalid_or_failed']}" + (" training/pending" if pending else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "search", "smoke", "status", "report", "show", "confirm"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--name", default="text-smoke" if name == "smoke" else "text-team",
                         help="Directory name inside runs/ (default text-team, smoke uses text-smoke)")
        if name not in ("report", "show", "status"):
            cmd.add_argument("--hours", type=float, default=5, help="Wall time for this invocation")
        if name in ("start", "search", "smoke"):
            cmd.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
            cmd.add_argument("--port", type=int, default=18421)
            cmd.add_argument("--external", action="store_true", help="Use an already running llama.cpp service")
            cmd.add_argument("--size", choices=res.MODELS, default=res.DEFAULT)
            cmd.add_argument("--agent")
            cmd.add_argument("--model")
        if name == "confirm":
            cmd.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name):
        parser.error("Use a plain run name, not a path")
    if hasattr(args, "hours") and not (math.isfinite(args.hours) and args.hours > 0):
        parser.error("--hours must be finite and positive")
    root = ROOT / "runs" / args.name
    if args.action == "status":
        return status(root)
    if args.action in ("report", "show"):
        report = generate(root)
        if args.action == "show":
            print(report.read_text(encoding="utf-8"))
            team = report.with_name("team.md")
            if team.is_file():
                print(team.read_text(encoding="utf-8"))
        print(report)
        return
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "start":
        with FileLock(str(root / "queue.lock"), timeout=0):
            pass
        logfile = root / "queue.log"
        with logfile.open("ab") as out:
            proc = subprocess.Popen([PY, "-B", str(Path(__file__).resolve()), "search", *sys.argv[2:]],
                                    cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT)
        try:
            code = proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            print(f"Started PID {proc.pid}. Follow with tail -f {logfile}")
        else:
            if code:
                raise ValueError(f"Launch failed. See {logfile}")
            print("Already finished", logfile)
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.set())
    execute(args, root)


if __name__ == "__main__":
    try:
        main()
    except InterruptedError as error:
        print(error, file=sys.stderr)
        sys.exit(124)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
