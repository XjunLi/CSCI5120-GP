from pathlib import Path
from lab.protocol import read,identity,digest,baseline
from statistics import mean,stdev
import csv,time,sys
root=Path('runs/blocks-wide')
def save(name,header,rows):
    dst=root/(name+'.csv')
    with dst.with_suffix('.tmp').open('w') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
    dst.with_suffix('.tmp').replace(dst)
def report():
    if not (root/'plan.json').exists():return False
    plan=read(root/'plan.json')
    proof=identity(plan)
    rows=[]
    ds={}
    cols=['kv_heads','window_pattern','mlp','expansion','value_gate']
    for p in sorted((root/'raw').glob('*.json')):
        d=read(p);s=d['seed'];i=d['index'];c=d['config']
        assert d['plan']==proof and plan['configs'][i]==c and (s,i) not in ds
        ds[s,i]=d
        if d['status']=='ok':assert d['tokens']==23920640 and d['steps']==730 and d['artifact_bytes']<=16000000
        rows.append([s,i,*[c[k] for k in cols],d['status'],*[d.get(k) for k in ['val_bpb','parameters','artifact_bytes','training_seconds','tokens','steps','origin','model_sha256']]])
    save('all','seed index kv_heads window_pattern mlp expansion value_gate status bpb params bytes seconds tokens steps origin sha256',rows)
    print(time.ctime(),len(ds),sum(d['status']=='ok' for d in ds.values()),flush=True)
    if len(rows)!=1080:return False
    assert set(ds)=={(42,i) for i in range(1080)}
    for d in ds.values():
        if d['status']=='ok':assert digest(Path(d['artifact']).read_bytes())==d['model_sha256']
    good=sorted([r for r in rows if r[7]=='ok'],key=lambda r:(r[8],r[1]))
    save('ranking','seed index kv_heads window_pattern mlp expansion value_gate status bpb params bytes seconds tokens steps origin sha256',good)
    print('verified',len(ds),len(good),flush=True)
    return True
while not report() and '--watch' in sys.argv:time.sleep(60)
