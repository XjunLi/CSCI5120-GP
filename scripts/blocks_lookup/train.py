import itertools,random,os
from pathlib import Path
from filelock import FileLock,Timeout
from lab.protocol import read,write,identity,digest,TRACKS,SEEDS,baseline
from research import load_run,measured
root=Path('runs/blocks-lookup')
root.mkdir(parents=True, exist_ok=True)
axes=TRACKS['blocks']
design=[baseline('team')|dict(zip(axes,v)) for v in itertools.product(*axes.values())]
runs={s:load_run(Path(f'runs/blocks-{s}')) for s in SEEDS}
plan=dict(design=design,seeds=list(SEEDS),selection='baseline, fixed, adaptive, controls; first valid by round, no score ranking',specs={str(s):identity(runs[s][0]) for s in SEEDS})
with FileLock(str(root/'plan.lock')):
    if (root/'plan.json').exists(): assert read(root/'plan.json')==plan
    else: write(root/'plan.json',plan)
def verify(d,c,p):
    assert d['config']==c and d['status'] in ('ok','oversize')
    assert d['steps']==730 and d['tokens']==23920640
    assert d['model_sha256']==digest(p.read_bytes())
    assert (d['artifact_bytes']<=16_000_000)==(d['status']=='ok')
for s in SEEDS:
    path=Path(f'runs/blocks-{s}')
    for p in [path/'baseline.json',*sorted((path/'fixed').glob('trial-*.json')),*sorted((path/'adaptive').glob('trial-*.json')),*sorted(Path('runs/blocks-study/controls').glob(f'{s}-*.json'))]:
        d=read(p)
        if d['status']!='ok':continue
        idx=design.index(d['config'])
        target=root/'raw'/f'{s}-{idx:02}.json'
        with FileLock(str(target)+'.lock'):
            if target.exists():continue
            verify(d,design[idx],p.with_suffix('.ptz'))
            write(target,dict(d,seed=s,index=idx,origin=str(p),plan=identity(plan)))
print('existing',len(list((root/'raw').glob('*.json'))))
for s in SEEDS:
    spec,data,_=runs[s]
    order=list(range(len(design)))
    random.Random(s).shuffle(order)
    for idx in order:
        target=root/'raw'/f'{s}-{idx:02}.json'
        try:lock=FileLock(str(target)+'.lock');lock.acquire(timeout=0)
        except Timeout:continue
        try:
            if target.exists():continue
            cfg=design[idx]
            print('start',s,idx,cfg)
            p=target.with_suffix('.ptz')
            d=measured(cfg,spec,data,p)
            d.update(config=cfg,seed=s,index=idx,origin='new',plan=identity(plan),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
            verify(d,cfg,p)
            write(target,d)
            print('done',s,idx,d['status'],d.get('val_bpb'))
        finally:lock.release()
print('finished')
