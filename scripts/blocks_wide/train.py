from pathlib import Path
import os,random,time,sys,subprocess
from filelock import FileLock, Timeout
from lab.protocol import read,write,identity,digest,SEEDS,BYTE_LIMIT
from research import load_run,measured
from architecture import design,axes
here=Path(__file__).resolve().parent
root=Path('runs/blocks-wide')
raw=root/'raw'
raw.mkdir(exist_ok=True)
prior=Path('runs/blocks-lookup')
configs=design()
old=read(prior/'plan.json')
reuse={configs.index(c|{'expansion':4}):i for i,c in enumerate(old['design'])}
assert len(reuse)==72
runs={s:load_run(Path(f'runs/blocks-{s}')) for s in [42]}
code={name:digest((here/name).read_bytes()) for name in ['train.py','architecture.py']}
extra=sum((here/name).stat().st_size for name in code)
plan=dict(configs=configs,code=code,specs={str(s):identity(runs[s][0]) for s in [42]},reuse={str(i):j for i,j in reuse.items()},selection='single training seed 42 only; full grid, rank by released development BPB; no confirmation evaluation')
plan_id=identity(plan)
with FileLock(str(root/'plan.lock')):
    if not (root/'plan.json').exists():write(root/'plan.json',plan)
    assert read(root/'plan.json')==plan
def path(s,i):return raw/f'{s}-{i:04}.json'
def run(s,i):
    dest=path(s,i)
    if dest.exists():return
    try:lock=FileLock(str(dest)+'.lock');lock.acquire(timeout=0)
    except Timeout:return
    try:
        if dest.exists():return
        c=configs[i]
        spec,data,_=runs[s]
        if i in reuse:
            prev=prior/'raw'/f'{s}-{reuse[i]:02}.json'
            r=read(prev)
            assert r['config']|{'expansion':4}==c and r['seed']==s
            artifact=(prev if r['origin']=='new' else Path(r['origin'])).with_suffix('.ptz')
            origin=str(prev)
        else:
            gpu=os.environ['CUDA_VISIBLE_DEVICES']
            while True:
                pids=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip().splitlines()
                if not set(pids)-{str(os.getpid())}:break
                print(time.ctime(),'waiting for GPU',gpu,flush=True)
                time.sleep(60)
            print(time.ctime(),'start',s,i,flush=True)
            artifact=dest.with_suffix('.ptz')
            try:r=measured(c,spec,data,artifact)
            except FloatingPointError as err:
                write(dest,dict(seed=s,index=i,config=c,plan=plan_id,status='nonfinite',reason=str(err),origin='new'))
                return
            origin='new'
        assert r['steps']==730 and r['tokens']==23920640 and r['model_sha256']==digest(artifact.read_bytes())
        r['code_bytes']+=extra
        r['artifact_bytes']+=extra
        if r['artifact_bytes']>BYTE_LIMIT:r['status']='oversize'
        assert r['status'] in ('ok','oversize')
        write(dest,dict(r,index=i,config=c,plan=plan_id,seed=s,origin=origin,artifact=str(artifact)))
        print(time.ctime(),'saved',s,i,r['status'],r.get('val_bpb'),flush=True)
    finally:lock.release()
order=[i for i in range(1080) if i not in reuse]
random.Random(5120).shuffle(order)
for i in list(reuse)+order:run(42,i)
while len(list(raw.glob('42-*.json')))<1080:
    time.sleep(15)
    for i in order:
        if not path(42,i).exists():run(42,i)
print('finished',flush=True)
