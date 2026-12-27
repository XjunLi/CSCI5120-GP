import csv,json,sys,time,hashlib,statistics as st
from pathlib import Path
from research import summary,read,identity
from lab.protocol import TRACKS,SEEDS,baseline,PROFILES
out=Path(__file__).resolve().parent
def save(name,header,rows):
    path=out/name
    with path.with_suffix('.tmp').open('w') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
def check():
    rows=[]
    pairs=[]
    refs=[]
    keys=list(TRACKS['blocks'])
    for seed in SEEDS:
        root=out.parent/f'blocks-{seed}'
        if not (root/'baseline.json').exists():continue
        spec=read(root/'spec.json')
        assert spec['track']=='blocks' and spec['profile']=='team' and spec['seed']==seed and spec['fixed']==PROFILES['team']
        refs.append({k:v for k,v in spec.items() if k!='seed'})
        assert refs[-1]==refs[0]
        base=read(root/'baseline.json')
        assert base['spec_id']==identity(spec)
        files=[root/'baseline.json']+sorted(root.glob('*/trial-*.json'))
        for path in files:
            d=read(path)
            c=d.get('config',{})
            if c:
                assert all(c[k]==v for k,v in baseline('team').items() if k not in keys)
            if d['status']=='ok':
                assert d['tokens']==23920640 and d['steps']==730 and d['artifact_bytes']<=16000000
                assert hashlib.sha256(path.with_suffix('.ptz').read_bytes()).hexdigest()==d['model_sha256']
            rows.append([seed,d.get('arm','baseline'),d['round'],d.get('parent_round'),d['status'],d.get('kept'),*[c.get(k) for k in keys],*[d.get(k) for k in ['val_bpb','parameters','artifact_bytes','tokens','steps','training_seconds','reason']]])
        if len(files)==13:
            s=summary(root,spec,None,base,False)
            assert s['fixed']['attempts']==s['adaptive']['attempts']==6
            (out/f'summary-{seed}.json').write_text(json.dumps(s,indent=2))
            pairs.append([seed,s['baseline_bpb'],s['fixed']['val_bpb'],s['adaptive']['val_bpb'],s['dev_fixed_minus_adaptive']])
    save('trials.csv','seed arm round parent status kept kv_heads window_pattern mlp value_gate val_bpb parameters artifact_bytes tokens steps training_seconds reason',rows)
    if len(pairs)==3:
        pairs.append(['mean',*[st.mean(col) for col in list(zip(*pairs))[1:]]])
        save('dev.csv','seed baseline fixed adaptive fixed_minus_adaptive',pairs)
        print(pairs,flush=True)
        return True
    return False
while not check() and '--watch' in sys.argv:
    time.sleep(60)
