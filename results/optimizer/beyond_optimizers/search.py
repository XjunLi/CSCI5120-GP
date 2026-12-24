import os,random,sys,time,traceback
from pathlib import Path
from importlib.metadata import version
from filelock import FileLock,Timeout
from lab import trainer
from lab.protocol import digest,identity,read,write,SEEDS,BYTE_LIMIT
from research import load_run,measured
import methods
import torch
assert version('pytorch-optimizer')=='4.1.1'
root=Path(__file__).resolve().parent
out=root/'raw'
out.mkdir(exist_ok=True)
trainer.optimizer_for=methods.make
rates={'soap':[.0003,.001,.003,.006,.01],'lion':[.0001,.0003,.001,.002,.004],
       'adamw':[.0003,.001,.003,.006,.01]}
for name in ('muon_pe','normuon','enhanced'):
    rates[name]=[.02,.04,.06,.08,.10]
runs={s:load_run(Path(f'runs/optimizer-{s}')) for s in SEEDS}
jobs=[]
rng=random.Random(5120)
cells=[(k,w) for k in range(5) for w in [.25,.5,.75]]
cells.remove((2,.5))
rng.shuffle(cells)
for k,w in [(2,.5)]+cells:
    for seed in SEEDS:
        names=list(rates)
        rng.shuffle(names)
        for n in names:
            jobs.append(dict(seed=seed,optimizer=n,matrix_lr=rates[n][k],warmdown=w))
files=[root/'methods.py',root/'search.py',Path(methods.SOAP.__module__.replace('.','/'))]
import inspect
files=files[:2]+[Path(inspect.getfile(c)) for c in (methods.SOAP,methods.Lion)]
plan=dict(jobs=jobs,specs={str(s):identity(runs[s][0]) for s in SEEDS},package='pytorch-optimizer==4.1.1',
          code={p.name:digest(p.read_bytes()) for p in files})
with FileLock(str(root/'plan.lock')):
    path=root/'plan.json'
    if path.exists(): assert read(path)==plan
    else: write(path,plan)
extra=sum(p.stat().st_size for p in files[:2])
for idx,j in enumerate(jobs):
    path=out/f'{idx:03}.json'
    try: lock=FileLock(str(path)+'.lock'); lock.acquire(timeout=0)
    except Timeout: continue
    try:
        if path.exists(): continue
        spec,data,_=runs[j['seed']]
        cfg=dict(spec['baseline'],**{k:v for k,v in j.items() if k!='seed'})
        artifact=path.with_suffix('.ptz')
        print(time.ctime(),idx,'start',j,flush=True)
        try:
            r=measured(cfg,spec,data,artifact)
            r['code_bytes']+=extra
            r['artifact_bytes']+=extra
            if r['artifact_bytes']>BYTE_LIMIT: r['status']='oversize'
            assert r['tokens']==23920640 and r['steps']==730
            assert r['model_sha256']==digest(artifact.read_bytes())
        except FloatingPointError as e:
            r={'status':'nonfinite','reason':str(e)}
        write(path,dict(r,job=idx,config=cfg,seed=j['seed'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],plan=identity(plan)))
        print(time.ctime(),idx,r['status'],r.get('val_bpb'),r.get('training_seconds'),flush=True)
    finally:
        lock.release()
print('worker done')
