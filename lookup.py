import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import time
from collections import Counter
from pathlib import Path

from filelock import FileLock, Timeout

from lab.lookup_space import FAMILIES, TARGET, SEED, plan
from lab.protocol import ROOT, REVISION, PROFILES, BYTE_LIMIT, digest, identity, source_hashes, read, write


def protocol(profile, data, graph):
    import torch
    from lab.lookup_train import training_device
    device = training_device(profile)
    if profile == "team":
        if "4090" not in torch.cuda.get_device_name():
            raise ValueError("Expected one RTX 4090")
        if data != read(ROOT / "lookup-data.json"):
            raise ValueError("Corpus differs from the registered team sample")
    hashes = source_hashes()
    hashes["lookup.py"] = digest((ROOT / "lookup.py").read_bytes().replace(b"\r\n", b"\n"))
    return dict(profile=profile, fixed=PROFILES[profile], seed=SEED, sources=hashes, data=data,
                upstream=REVISION, torch=str(torch.__version__), cuda=torch.version.cuda,
                python=platform.python_version(), device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",
                graph=graph and profile=="team", plan_sha256=identity(plan(profile)), byte_limit=BYTE_LIMIT)


def register(folder, spec):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("rows", "artifacts", "locks", "workers"):
        (folder/name).mkdir(exist_ok=True)
    with FileLock(folder/"registry.lock", timeout=60):
        path = folder/"spec.json"
        if not path.exists():
            if any((folder/"rows").glob("*.json")):
                raise ValueError("Missing registry")
            write(path, spec)
        if read(path)!=spec:
            raise ValueError("Protocol drift. Refusing to mix runs.")


def claim(folder, rows, stop):
    with FileLock(folder/"queue.lock", timeout=60):
        running = Counter()
        good = Counter()
        done = {int(p.stem) for p in (folder/"rows").glob("*.json")}
        failed = {int(p.stem) for p in (folder/"rows").glob("*.failed")}
        for idx in done:
            if idx not in failed:
                good[rows[idx]["config"]["optimizer"]] += 1
        need = Counter(r["config"]["optimizer"] for r in rows[:stop])
        for row in rows:
            i = row["index"]
            family = row["config"]["optimizer"]
            if i in done or stop <= i < TARGET or good[family]+running[family]>=need[family]:
                continue
            lock = FileLock(folder/"locks"/f"{i:04d}.lock")
            try:
                lock.acquire(timeout=0)
            except Timeout:
                running[family] += 1
                continue
            return row,lock
        if sum(good.values())<stop and not running:
            raise RuntimeError("Reserve exhausted")
        return None, None


def worker(args):
    import torch
    from lab.corpus import corpus
    from lab.lookup_train import Engine
    folder=args.folder
    data, manifest=corpus(args.profile)
    spec=protocol(args.profile,manifest,not args.eager)
    register(folder,spec)
    runner=Engine(args.profile,data,not args.eager)
    spec_id=identity(spec)
    rows=plan(args.profile)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    meta=dict(job=os.environ.get("SLURM_JOB_ID","local"),host=socket.gethostname(),
              devices=os.environ.get("CUDA_VISIBLE_DEVICES","cpu"),commit=commit,spec_id=spec_id)
    deadline=time.monotonic()+args.seconds
    print(json.dumps(dict(meta,stream=runner.stream_hash)),flush=True)
    processed=0
    while time.monotonic()<deadline and (not args.limit or processed<args.limit):
        item,lock=claim(folder,rows,args.stop)
        if item is None:
            break
        i=item["index"]
        stem=f"{i:04d}"
        try:
            start=time.time()
            part=folder/"artifacts"/(stem+".part")
            print(f"begin {stem} {item['config']['optimizer']} {item['recipe']}",flush=True)
            write(folder/"workers"/(meta["job"]+".json"),dict(meta,index=i,start=start))
            try:
                result=runner.run(item["config"],part)
            except FloatingPointError as e:
                result=dict(status="nonfinite",reason=str(e))
            row=dict(item,**meta,**result,start=start,end=time.time())
            if row["status"]=="ok":
                if row["steps"]!=spec["fixed"]["steps"] or row["tokens"]!=row["steps"]*spec["fixed"]["batch_tokens"]:
                    raise RuntimeError("Training budget mismatch")
                os.replace(part,folder/"artifacts"/(stem+".ptz"))
            row["checksum"]=identity(row)
            with FileLock(folder/"queue.lock",timeout=60):
                if row["status"]!="ok":
                    (folder/"rows"/(stem+".failed")).touch()
                write(folder/"rows"/(stem+".json"),row)
            print(f"end {stem} {row['status']} {row.get('val_bpb')} {row.get('training_seconds')}",flush=True)
            processed+=1
        finally:
            lock.release()
    print("worker complete",processed,flush=True)


def atomic_csv(path, data):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        keys=list(dict.fromkeys(k for row in data for k in row))
        wr=csv.DictWriter(f,fieldnames=keys)
        wr.writeheader()
        wr.writerows(data)
    os.replace(tmp,path)


def flat(r):
    return {**{k:v for k,v in r.items() if k!="config"},**r["config"]}


def export_table(folder, check_models=False):
    spec=read(folder/"spec.json")
    rows=plan(spec["profile"])
    if identity(rows)!=spec["plan_sha256"] or spec["seed"]!=SEED:
        raise ValueError("Unexpected design")
    good,errors,streams=[],[],set()
    for p in sorted((folder/"rows").glob("*.json")):
        row=read(p)
        check=row.pop("checksum")
        if identity(row)!=check or row["spec_id"]!=identity(spec) or any(row[k]!=v for k,v in rows[int(p.stem)].items()):
            raise ValueError(f"Bad trial {p.name}")
        row["checksum"]=check
        if row["status"]!="ok":
            errors.append(flat(row))
            continue
        if not (row["steps"]==spec["fixed"]["steps"] and row["tokens"]==spec["fixed"]["steps"]*spec["fixed"]["batch_tokens"]
                and row["artifact_bytes"]<=BYTE_LIMIT and 0<row["val_bpb"]<float("inf")):
            raise ValueError(f"Infeasible trial {p.name}")
        if check_models and digest((folder/"artifacts"/(p.stem+".ptz")).read_bytes())!=row["model_sha256"]:
            raise ValueError(f"Model mismatch: {p.stem}")
        streams.add(row["stream_sha256"])
        good.append(flat(row))
    if len(streams)>1 or len({r["id"] for r in good})!=len(good):
        raise ValueError("Sampling mismatch or duplicate")
    counts=Counter(r["optimizer"] for r in good)
    if good:
        atomic_csv(folder/"lookup_table.csv",good)
    if errors:
        atomic_csv(folder/"failed.csv",errors)
    stats=dict(completed=len(good),failed=len(errors),families=dict(counts),
               completed_blocks=sum(n==len(FAMILIES) for n in Counter(r["block"] for r in good).values()),
               train_gpu_hours=sum(r["training_seconds"] for r in good)/3600,
               stream=sorted(streams),target=TARGET)
    write(folder/"progress.json",stats)
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["plan","worker","export"])
    p.add_argument("folder",type=Path)
    p.add_argument("--profile",choices=["team","smoke"],default="team")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--seconds",type=int,default=82000)
    p.add_argument("--stop",type=int,choices=range(1,TARGET+1),metavar="COUNT",default=TARGET)
    p.add_argument("--check-models",action="store_true")
    args=p.parse_args()
    if args.action=="worker":
        worker(args)
    elif args.action=="plan":
        args.folder.mkdir(parents=True,exist_ok=True)
        table=[flat(r) for r in plan(args.profile)]
        atomic_csv(args.folder/"design.csv",table[:TARGET])
        atomic_csv(args.folder/"reserve.csv",table[TARGET:])
    else:
        print(json.dumps(export_table(args.folder,args.check_models)))
