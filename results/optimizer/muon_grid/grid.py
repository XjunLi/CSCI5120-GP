import sys, os, random, itertools
from pathlib import Path
from research import load_run, measured
from lab.protocol import read,write,identity,digest,SEEDS,TRACKS
from filelock import FileLock
root=Path(__file__).resolve().parent
axes=TRACKS["optimizer"]
jobs=list(itertools.product(SEEDS,axes["matrix_lr_scale"],axes["warmdown"]))
random.Random(42).shuffle(jobs)
worker=int(sys.argv[1])
with FileLock(str(root/f'{worker}.lock'),timeout=0):
 runs={seed:load_run(Path(f'runs/optimizer-{seed}')) for seed in SEEDS}
 for i,(seed,lr,wd) in enumerate(jobs):
  if i%2!=worker: continue
  spec,data,_=runs[seed]
  config=dict(spec['baseline'],matrix_lr_scale=lr,warmdown=wd)
  meta=dict(seed=seed,config=config,spec_id=identity(spec),job=i,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
  path=root/f's{seed}-lr{lr}-wd{wd}.json'
  artifact=path.with_suffix('.ptz')
  if path.exists():
   r=read(path)
   assert all(r[k]==v for k,v in meta.items())
  else:
   print('start',i,path.name,flush=True)
   r=dict(measured(config,spec,data,artifact),**meta)
   write(path,r)
  assert r['steps']==730 and r['tokens']==23920640 and r['status']=='ok' and r['artifact_bytes']<=16000000
  assert digest(artifact.read_bytes())==r['model_sha256']
  print('ok',i,path.name,r['val_bpb'],r['training_seconds'],flush=True)
 print('finished',worker)
