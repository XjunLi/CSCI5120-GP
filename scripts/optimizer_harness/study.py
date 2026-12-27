import os
for _var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[_var]='1'
import json
import time
import sys
from datetime import datetime,timezone
import subprocess
import random
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from runtime import SHARED,RUN,DATA,ROOT,BASE,CLI,WORKER,MODEL,SHA,dump,sha,http
from search import Domain,SEEDS,BUDGET,EXTERNAL,CUSTOM,BASELINES,transition,blank
from bridge import make_server,propose,versions,SAMPLING,hashtext

OUT=RUN/'step'
ORACLE=ROOT/'oracle.py'
SPEC=RUN/'protocol.json'
ARMS=EXTERNAL+CUSTOM+BASELINES


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load(f):
    return json.loads(f.read_text(encoding='utf8'))


def freeze():
    meta=load(RUN/'logs'/'server.json')
    assert meta['model']==MODEL and meta['sha256']==SHA
    props=http('/props')
    assert props['model_alias']==MODEL and Path(props['model_path']).name==Path(meta['args'][5]).name
    ver=versions(EXTERNAL)
    files=[ROOT/f for f in ('study.py','bridge.py','runtime.py','search.py')]
    files.extend([ORACLE,DATA/'design.csv',DATA/'measurements.csv'])
    spec=dict(protocol=1,model=MODEL,model_sha=SHA,server_sha=meta['server_sha'],server_build=props['build_info'],
              sampling=SAMPLING,versions=ver,arms=ARMS,seeds=SEEDS,training_seed=42,budget=BUDGET,
              fixed_anchors=0,shortlist=16,inputs={p.name:sha(p) for p in files},
              shared={f:sha(SHARED/f) for f in ('bridge.py','harness_worker.py','search_core.py','domains.json')},
              cli_sha={k:sha(v) for k,v in CLI.items()},numpy=np.__version__,
              primary=['evolve','fixed'],secondary=['route_only','plain','no_rollback','random_rules','blind'],
              metrics=['best_bpb_20','best_bpb_6','mean_simple_regret_1_to_20','top10_hit','elapsed','tokens'],
              validation='Lock dev winners per run at 20 before evaluation. Compare only fixed nominees on independent text. Never return held-out scores to policies.',
              exclusions='No score-dependent stopping. Retry only transport errors with identical prompt and seed. No replacement by other agents.',
              design_note='Optimizer table and earlier aggregate findings were known to the designer. Benchmark agents receive only public axes and own trajectory. Retrospective on this grid.')
    if SPEC.exists():
        old=load(SPEC)
        assert {k:v for k,v in old.items() if k!='frozen_at'}==spec,'changed protocol'
    else:
        dump(SPEC,spec|dict(frozen_at=now()))
    return ver


@contextmanager
def oracle():
    p=subprocess.Popen([sys.executable,'-B','-u',str(ORACLE),'--budget',str(BUDGET)],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',cwd=ORACLE.parent)
    def query(idx,number):
        p.stdin.write(str(idx)+'\n')
        p.stdin.flush()
        reply=json.loads(p.stdout.readline())
        assert reply['used']==number and reply['index']==idx and reply['remaining']==BUDGET-number
        return reply
    try:
        yield query
    finally:
        p.stdin.close()
        assert p.wait(timeout=20)==0


def one(arm,dom,server,ver):
    seed=dom.seed
    folder=OUT/str(seed)
    path=folder/(arm+'.json')
    hist=[]
    state=blank()
    if path.exists():
        old=load(path)
        assert old['seed']==seed and old['arm']==arm and old['protocol']==sha(SPEC)
        hist=old['history']
        if len(hist)==BUDGET:
            return old
    start=now() if not hist else old['started']
    with oracle() as score:
        for t,r in enumerate(hist,1):
            assert score(r['index'],t)['val_bpb']==r['bpb']
            state=r['after']
        while len(hist)<BUDGET:
            t=len(hist)+1
            start_time=time.perf_counter()
            fields={}
            if arm in BASELINES:
                idx=dom.propose_baseline(arm,hist)
                fields['effective']='ANY'
            else:
                task=dom.task(arm,hist,state)
                for attempt in range(3):
                    try:
                        text,log=propose(server,arm,task,ver.get(arm))
                        idx,meta=dom.parse(task,text)
                        fields.update(meta,wire=log,effective=task['effective'],pool_size=len(task['pool']),
                                      pool_hash=hashtext(str(task['pool'])),n_retries=attempt)
                        break
                    except Exception as e:
                        failure=dict(time=now(),arm=arm,seed=seed,turn=t,error=repr(e)[:250],
                                     transport=server.errors,other=server.misc,partial=server.wire)
                        with (OUT/'errors.jsonl').open('a',encoding='utf8') as f:
                            print(json.dumps(failure),file=f)
                        print('retry',arm,seed,t,repr(e)[:140],server.errors,flush=True)
                        if attempt==2 or server.wire and 'answer' in server.wire[0]:
                            raise
                        time.sleep(4)
            assert idx not in {r['index'] for r in hist}
            seconds=time.perf_counter()-start_time
            reply=score(idx,t)
            inc=hist[-1]['best'] if hist else None
            bpb=reply['val_bpb']
            row=dict(turn=t,index=idx,code=dom.codes[idx],bpb=bpb,best=reply['best_bpb'],
                     improved=inc is not None and bpb<inc,before=state,seconds=seconds,**fields)
            hist.append(row)
            state,change=transition(arm,seed,state,hist)
            row.update(after=state,change=change)
            out=dict(arm=arm,seed=seed,started=start,updated=now(),protocol=sha(SPEC),history=hist,
                     nominee=min(hist,key=lambda r:r['bpb'])['index'])
            dump(path,out)
            if t%5==0:
                print(now(),seed,arm,t,format(row['best'],'.6f'),round(seconds,2),flush=True)
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    vs=freeze()
    s=make_server()
    print('frozen',sha(SPEC),vs,flush=True)
    try:
        for seed in SEEDS:
            d=Domain(seed)
            for arm in BASELINES:
                one(arm,d,s,vs)
        for seed in SEEDS:
            d=Domain(seed)
            arms=CUSTOM+EXTERNAL
            random.Random(seed+701).shuffle(arms)
            for arm in arms:
                one(arm,d,s,vs)
    finally:
        s.shutdown()
        s.server_close()
    print('ALL DONE',now(),flush=True)


if __name__=='__main__':
    main()
