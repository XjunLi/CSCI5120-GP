"""Fresh, development-only tokenizer × context ablation. Run via bash scripts/text/run.sh grid."""
import argparse
from collections import deque
import datetime as dt
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tarfile
import time

from filelock import FileLock, Timeout

from lab.protocol import ROOT, digest, identity, read, source_hashes, write
from research import environment, measured
from text_lab import queue_text as queue
from text_lab.grid_plan import (check_metrics, checked_row, completed, config_for,
                                job_name, make_plan, verify_data)

PYTHON = [sys.executable, "-B", "-m", "text_lab.grid"]


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def train_one(root, index, gpu, plan_id):
    plan = read(root / "plan.json")
    profile = plan["profile"]
    if plan_id != identity(plan) or plan["sources"] != source_hashes():
        raise ValueError("Plan or controlled source changed")
    job = plan["jobs"][index]
    seed, vocab, _ = job
    stem = root / "cells" / job_name(job)
    if stem.with_suffix(".json").exists():
        raise ValueError(f"Cell already completed: {stem}")
    if environment(profile) != plan["environment"]:
        raise ValueError("Python, package, CUDA or device mismatch with first search")
    data, _ = verify_data(profile, plan["data_id"], [vocab])
    cfg = config_for(job, profile)
    # A partial export has no committed JSON. A retry starts from scratch.
    tmp = stem.with_suffix(".part")
    row = measured(cfg, dict(profile=profile, seed=seed), data, tmp)
    check_metrics(row, profile)
    if digest(tmp.read_bytes()) != row["model_sha256"]:
        raise ValueError(f"Bad export: {stem}")
    row.update(seed=seed, config=cfg, plan_id=plan_id, gpu=gpu,
               uuid=os.environ.get("CUDA_VISIBLE_DEVICES", ""), finished=now())
    row["checksum"] = identity(row)
    tmp.replace(stem.with_suffix(".ptz"))
    write(stem.with_suffix(".json"), row)


def pending(root, plan):
    return [i for i, job in enumerate(plan["jobs"])
            if not (root / "cells" / (job_name(job) + ".json")).exists()]


def schedule(root, plan, devices, state, end):
    todo = pending(root, plan)
    total = len(plan["jobs"])
    count = total - len(todo)
    active = {}
    plan_id = identity(plan)
    flags = ["--smoke"] if plan["profile"] == "smoke" else []
    try:
        while todo or active:
            queue.check_time(end)
            changed = False
            for gpu, uuid in devices.items():
                if gpu in active:
                    proc, idx = active[gpu]
                    if proc.poll() is None:
                        continue
                    del active[gpu]
                    job = plan["jobs"][idx]
                    if proc.returncode:
                        raise RuntimeError(f"{job_name(job)} exited {proc.returncode}, see {root}/gpu-{gpu}.log")
                    row = checked_row(root, plan, job)
                    count += 1
                    score = f"{row['val_bpb']:.6f} BPB" if row["status"] == "ok" else "oversize"
                    queue.log(f"[{count}/{total}] GPU {gpu} {job_name(job)} {score} {row['elapsed_seconds']:.1f}s")
                    changed = True
                if todo:
                    queue.check_time(end)
                    idx = todo.pop(0)
                    label = job_name(plan["jobs"][idx])
                    cmd = PYTHON + ["_cell", str(idx), gpu, plan_id] + flags
                    queue.log(f"GPU {gpu} start {label} | {(end-time.monotonic())/60:.1f} min left")
                    with (root / f"gpu-{gpu}.log").open("a", encoding="utf-8") as out:
                        print(now(), label, file=out, flush=True)
                        proc = subprocess.Popen(cmd, cwd=ROOT, env=queue.worker_env(uuid),
                                                stdout=out, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, start_new_session=True)
                    active[gpu] = (proc, idx)
                    changed = True
            if changed:
                state["active"] = {g: job_name(plan["jobs"][idx]) for g, (_, idx) in active.items()}
                write(root / "state.json", state)
            if active:
                queue.STOP.wait(0.4)
    finally:
        for proc, _ in active.values():
            queue.terminate(proc)


def report(root, plan, pack=False):
    from text_lab import grid_report, grid_search

    with FileLock(str(root / "report.lock"), timeout=30):
        (root / "report").mkdir(exist_ok=True)
        rows = completed(root, plan)
        grid_search.generate(root, plan, rows)
        path = grid_report.generate(root, plan, rows)
        if not pack:
            return path
        # Export analysis inputs, not weights, subprocess logs or holdout results.
        target = root / "results.tar.gz"
        tmp = root / "results.tar.gz.part"
        with tarfile.open(tmp, "w:gz") as archive:
            files = [root / "plan.json", root / "state.json", root / "sessions.jsonl"]
            files += list((root / "report").iterdir())
            files += list((root / "cells").glob("*.json"))
            for item in sorted(files):
                if item.is_file() and not item.is_symlink() and item.suffix in (".json", ".jsonl", ".md", ".svg", ".csv"):
                    archive.add(item, arcname=str(item.relative_to(root)), recursive=False)
        tmp.replace(target)
        return target


def preflight(root, source, profile):
    plan = make_plan(source, profile)
    if (root / "plan.json").exists():
        if read(root / "plan.json") != plan:
            raise ValueError("Grid plan changed. Restore the original experiment, sources and data.")
    elif (root / "cells").exists() and any((root / "cells").iterdir()):
        raise ValueError("Grid cells found without their plan. Restore plan.json before resuming.")
    done = completed(root, plan, verify_models=True)
    n = len(plan["jobs"]) - len(done)
    old = [row["elapsed_seconds"] for history in plan["history"].values()
           for row in [history["baseline"], *history["fixed"], *history["adaptive"]] if row["status"] == "ok"]
    typical = statistics.median(old)
    waves = math.ceil(n / (2 if profile == "team" else 1))
    queue.log(f"{profile} | {len(done)}/{len(plan['jobs'])} done, {n} pending | "
              f"first search median {typical:.1f}s | rough estimate {waves*typical/60:.1f} min + overhead")
    return plan


def execute(root, source, profile, minutes):
    start = time.monotonic()
    budget = minutes * 60
    # Reserve time for child shutdown and reports within the requested allocation.
    end = start + budget - min(15, budget * .05)
    with FileLock(str(root / "queue.lock"), timeout=0):
        plan = preflight(root, source, profile)
        if not pending(root, plan):
            print("Grid already complete.", report(root, plan))
            return
        if not (root / "plan.json").exists():
            write(root / "plan.json", plan)
        (root / "cells").mkdir(exist_ok=True)
        state = dict(pid=os.getpid(), started=now(), minutes=minutes, status="running", active={})
        write(root / "state.json", state)
        try:
            lock_name = "cpu.lock" if profile == "smoke" else "gpu23.lock"
            with FileLock(str(ROOT / "runs" / lock_name), timeout=0):
                devices = {"cpu": ""} if profile == "smoke" else queue.gpu_devices()
                state["devices"] = devices
                schedule(root, plan, devices, state, end)
            state["status"] = "finished"
        except BaseException as exc:
            reason = "已停止或时间已到，重新执行 grid start 并指定剩余分钟数即可继续。" if isinstance(exc, InterruptedError) else str(exc)
            state.update(status="paused" if isinstance(exc, InterruptedError) else "error", reason=reason)
            raise
        finally:
            state.update(active={}, ended=now(), elapsed_seconds=round(time.monotonic() - start, 2))
            write(root / "state.json", state)
            with (root / "sessions.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(state), file=log)
            total = len(plan["jobs"])
            count = total - len(pending(root, plan))
            queue.log(f"grid_{state['status']} {count}/{total}, {state['elapsed_seconds']}s")
            queue.log("Report", report(root, plan))


def status(root):
    if not (root / "plan.json").is_file():
        print("尚无计划。首次启动用 bash scripts/text/run.sh grid start，若已启动请看 grid logs。")
        return
    plan = read(root / "plan.json")
    rows = completed(root, plan)
    state = read(root / "state.json") if (root / "state.json").exists() else {}
    print(f"{state.get('status', 'preparing')} | {len(rows)}/{len(plan['jobs'])} 已完成")
    if state.get("status") == "running":
        elapsed = (dt.datetime.now().astimezone() - dt.datetime.fromisoformat(state["started"])).total_seconds()
        print(f"PID {state['pid']} | 已用 {elapsed/60:.1f} 分钟，预算剩余 {max(0,state['minutes']-elapsed/60):.1f} 分钟")
        for gpu, label in state["active"].items():
            print(f"GPU {gpu} · {label}")
    if state.get("reason"):
        print(state["reason"])
    for seed in plan["seeds"]:
        subset = [r for r in rows if r["seed"] == seed]
        ok = [r for r in subset if r["status"] == "ok"]
        print(f"seed {seed} · {len(subset)}/20，合规 {len(ok)}", end="")
        if ok:
            best = min(ok, key=lambda r: r["val_bpb"])
            print(f" · 暂时最低 {best['val_bpb']:.6f} BPB，词表 {best['config']['vocab_size']}，"
                  f"上下文 {best['config']['context']}", end="")
        print()


def start(root, args):
    with FileLock(str(root / "queue.lock"), timeout=0):
        pass
    cmd = PYTHON + ["run", "--minutes", str(args.minutes)] + (["--smoke"] if args.smoke else [])
    log = root / "queue.log"
    with log.open("ab") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        code = proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        print(f"Grid PID {proc.pid} · {args.minutes:g} min · {log}")
    else:
        if code:
            tail = log.read_text(errors="replace").splitlines()[-2:]
            raise RuntimeError(f"Launch failed. See {log}\n" + "\n".join(tail))
        print("Already finished.", log)


def follow(root):
    """Follow the detached job until it releases its lock, even after a pause or failure."""
    try:
        with (root / "queue.log").open(encoding="utf-8", errors="replace") as stream:
            print("Ctrl+C 退出日志，后台任务继续。任务结束后自动返回终端。")
            print("".join(deque(stream, maxlen=35)), end="", flush=True)
            while True:
                try:
                    with FileLock(str(root / "queue.lock"), timeout=0):
                        print(stream.read(), end="", flush=True)
                        return
                except Timeout:
                    print(stream.read(), end="", flush=True)
                    time.sleep(1)
    except KeyboardInterrupt:
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "start", "run", "status", "logs", "show", "pack", "stop", "_cell"):
        sub = commands.add_parser(name)
        sub.add_argument("--smoke", action="store_true", help="CPU smoke test with runs/text-smoke")
        if name in ("start", "run"):
            sub.add_argument("--minutes", type=float, default=90, help="Wall time for this invocation")
        if name == "_cell":
            sub.add_argument("index", type=int)
            sub.add_argument("gpu")
            sub.add_argument("plan_id")
    args = parser.parse_args()
    profile = "smoke" if args.smoke else "team"
    root = ROOT / "runs" / ("text-grid-smoke" if args.smoke else "text-grid")
    source = ROOT / "runs" / ("text-" + profile)
    if args.action == "_cell":
        return train_one(root, args.index, args.gpu, args.plan_id)
    if args.action == "check":
        preflight(root, source, profile)
    elif args.action in ("start", "run"):
        if not 0 < args.minutes < math.inf:
            parser.error("--minutes must be finite and positive")
        root.mkdir(parents=True, exist_ok=True)
        if args.action == "start":
            return start(root, args)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: queue.STOP.set())
        execute(root, source, profile, args.minutes)
    elif args.action == "status":
        status(root)
    elif args.action == "logs":
        follow(root)
    elif args.action == "stop":
        state = read(root / "state.json")
        pid = state["pid"]
        proc = Path("/proc") / str(pid)
        cmd = (proc / "cmdline").read_bytes().split(b"\0") if proc.exists() else []
        if (state["status"] != "running" or cmd[1:5] != [b"-B", b"-m", b"text_lab.grid", b"run"]
                or (b"--smoke" in cmd) != args.smoke or (proc / "cwd").resolve() != ROOT):
            raise ValueError("No matching Linux grid process; nothing stopped")
        os.kill(pid, signal.SIGTERM)
        print(f"Stop requested for grid PID {pid}")
    else:
        if args.action == "pack":
            with FileLock(str(root / "queue.lock"), timeout=0):
                plan = read(root / "plan.json")
                print(report(root, plan, pack=True))
        else:
            plan = read(root / "plan.json")
            path = report(root, plan)
            print(path.read_text(encoding="utf-8"))
            search = path.with_name("search.md")
            if search.exists():
                print(search.read_text(encoding="utf-8"))
            print(path)


if __name__ == "__main__":
    try:
        main()
    except InterruptedError:
        sys.exit(124)
    except (Timeout, OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"Grid: {error}")
