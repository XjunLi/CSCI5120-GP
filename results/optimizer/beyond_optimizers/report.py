from pathlib import Path
import json,hashlib,csv,os,time,sys,subprocess,statistics as st
from collections import defaultdict
root=Path(__file__).resolve().parent
plan=json.loads((root/'plan.json').read_text())
pid=hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def csvsave(file,header,rows):
    p=root/(file+'.'+str(os.getpid())+'.tmp')
    with p.open('w') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
    p.replace(root/file)
def report():
    records=sorted((root/'raw').glob('*.json'))
    full=len(records)==len(plan['jobs'])
    scores=defaultdict(dict)
    rows=[]
    counts=defaultdict(int)
    for p in records:
        r=json.loads(p.read_text())
        i=int(p.stem)
        j=plan['jobs'][i]
        assert r['job']==i and r['plan']==pid and r['seed']==j['seed']
        assert all(r['config'][k]==j[k] for k in ['optimizer','matrix_lr','warmdown'])
        key=(j['optimizer'],j['matrix_lr'],j['warmdown'])
        counts[r['status']]+=1
        if r['status']=='ok':
            assert r['steps']==730 and r['tokens']==23920640 and r['artifact_bytes']<=16000000
            if full: assert hashlib.sha256(p.with_suffix('.ptz').read_bytes()).hexdigest()==r['model_sha256']
            scores[key][r['seed']]=r
        rows.append([i,*key,r['seed'],r['status'],*[r.get(k) for k in ['val_bpb','training_seconds','peak_vram_mib','steps','tokens','artifact_bytes','gpu','model_sha256']]])
    csvsave('trials.csv','job optimizer lr warmdown seed status bpb seconds peak_mib steps tokens bytes gpu sha256',rows)
    groups=[]
    for key,rs in scores.items():
        if len(rs)!=3: continue
        b=[rs[s]['val_bpb'] for s in (42,43,44)]
        groups.append([*key,*b,st.mean(b),st.stdev(b),st.mean(r['training_seconds'] for r in rs.values()),max(r['peak_vram_mib'] for r in rs.values())])
    groups.sort(key=lambda r:r[6])
    csvsave('grid.csv','optimizer lr warmdown seed42 seed43 seed44 mean_bpb sample_sd mean_seconds peak_mib',groups)
    print(time.ctime(),len(records),dict(counts),len(groups),'complete cells',flush=True)
    if full:
        best=[]
        loo=[]
        for name in sorted(set(j['optimizer'] for j in plan['jobs'])):
            subset=[g for g in groups if g[0]==name]
            if not subset: continue
            tests=[]
            for i in range(3):
                def fit(g): return st.mean(g[3+k] for k in range(3) if k!=i),g[1],g[2]
                winner=min(subset,key=fit)
                tests.append(winner[3+i])
                loo.append([name,42+i,winner[1],winner[2],fit(winner)[0],tests[-1]])
            best.append([*subset[0],len(subset),st.mean(tests)])
        csvsave('by_method.csv','optimizer lr warmdown seed42 seed43 seed44 mean_bpb sample_sd mean_seconds peak_mib complete_cells held_seed_mean',best)
        csvsave('held_seed.csv','optimizer seed lr warmdown selection_mean held_seed_bpb',loo)
        print('All records checked',flush=True)
    return full
while not report() and '--watch' in sys.argv:
    if all(subprocess.run(['tmux','has-session','-t','beyond'+str(i)],stderr=subprocess.DEVNULL).returncode for i in (0,1)):
        if not report(): raise SystemExit('Workers exited early')
        break
    time.sleep(30)
