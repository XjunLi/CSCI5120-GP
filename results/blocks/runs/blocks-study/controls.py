from pathlib import Path
from research import load_run, measured
from lab.protocol import SEEDS,TRACKS,identity,read,write,digest
import sys,subprocess
root=Path(__file__).resolve().parent/'controls'
root.mkdir(exist_ok=True)
for seed in SEEDS:
    run=Path(f'runs/blocks-{seed}')
    if not (run/'baseline.json').exists():continue
    spec,data,base=load_run(run)
    for key,vals in TRACKS['blocks'].items():
        for v in vals:
            if base['config'][key]==v: continue
            if '--finish' not in sys.argv and (key,v) not in [('kv_heads',1),('value_gate','constant')]:continue
            cfg=base['config']|{key:v}
            records=[read(p) for p in run.glob('*/trial-*.json')]
            if any(d.get('config')==cfg and d['status']=='ok' for d in records):continue
            path=root/f'{seed}-{key}-{v}.json'
            if path.exists():continue
            print('start',path,flush=True)
            artifact=path.with_suffix('.ptz')
            d=measured(cfg,spec,data,artifact)
            assert d['steps']==730 and d['tokens']==23920640 and d['status']=='ok' and d['artifact_bytes']<=16000000
            assert d['model_sha256']==digest(artifact.read_bytes())
            write(path,dict(d,config=cfg,seed=seed,spec_id=identity(spec),change={key:v}))
            print('ok',d['val_bpb'],flush=True)
print('complete')
