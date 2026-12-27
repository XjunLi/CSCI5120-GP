from pathlib import Path
from lab.protocol import read,identity,digest,SEEDS,TRACKS,baseline
from statistics import mean
import csv
here=Path(__file__).resolve().parent
base=baseline('team')
allruns=[]
for s in SEEDS:
    root=here.parent/f'blocks-{s}'
    paths=[root/'baseline.json',*sorted(root.glob('*/trial-*.json')),*sorted((here/'controls').glob(f'{s}-*.json'))]
    for p in paths:
        r=read(p)
        if r['status']!='ok':continue
        assert r['tokens']==23920640 and r['steps']==730 and r['artifact_bytes']<=16000000
        assert digest(p.with_suffix('.ptz').read_bytes())==r['model_sha256']
        if p.parent.name=='controls':assert r['spec_id']==identity(read(root/'spec.json'))
        allruns.append((s,str(p.relative_to(here.parent)),r))
fields=['kv_heads','window_pattern','mlp','value_gate']
metrics=['val_bpb','parameters','artifact_bytes','training_seconds','steps','tokens','model_sha256']
with (here/'all_valid.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['seed','record',*fields,*metrics])
    for s,p,r in allruns:w.writerow([s,p,*[r['config'][k] for k in fields],*[r[k] for k in metrics]])
print('all',len(allruns),'seconds',sum(r['training_seconds'] for s,p,r in allruns))
with (here/'paired.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('field value seed42 seed43 seed44 mean_bpb delta_vs_baseline parameters mean_bytes mean_seconds n42 n43 n44'.split())
    for k,v in [('baseline','default')]+[(k,v) for k,vs in TRACKS['blocks'].items() for v in vs if v!=base[k]]:
        cfg=base if k=='baseline' else base|{k:v}
        grouped=[[r for seed,p,r in allruns if s==seed and r['config']==cfg] for s in SEEDS]
        if not all(grouped): print('missing',k,v);continue
        def means(m):return [mean(r[m] for r in group) for group in grouped]
        b=means('val_bpb')
        if k=='baseline':ref=mean(b)
        row=[k,v,*b,mean(b),mean(b)-ref,*[mean(means(m)) for m in metrics[1:4]],*map(len,grouped)]
        w.writerow(row)
        print(k,v,round(mean(b),6),round(mean(b)-ref,6),round(row[9],1),row[-3:])
