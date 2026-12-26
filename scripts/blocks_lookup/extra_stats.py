from extra_verify import *
from collections import defaultdict
def loadcsv(name):
    with (RUN/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def test(a,b,key):
    x=np.asarray([vals[a,s][key]-vals[b,s][key] for s in range(5120,5120+(3 if 'native' in [a[0],b[0]] else 10))])
    signs=np.asarray(list(itertools.product([-1,1],repeat=len(x))))
    p=np.mean(np.abs(signs@x/len(x))>=abs(x.mean())-1e-12)
    return [*a,*b,metrics[key],len(x),x.mean(),sum(x<0),sum(x==0),sum(x>0),p]
scores=load42()
order=sorted(range(72),key=scores.__getitem__)
fresh={int(r['index']):float(r['fresh']) for r in loadcsv('holdout_scores')+loadcsv('extra/holdout_scores')}
runs=defaultdict(list)
for x in loadcsv('queries')+loadcsv('extra/queries'):
    runs[(x.get('group','step'),x['arm']),int(x['seed'])].append(int(x['index']))
vals={}
metrics='best6 best20 regret average_regret hit1 hit10 fresh transfer kv_levels window_levels mlp_levels gate_levels'.split()
assert len(runs)==378
for k,idx in runs.items():
    assert len(set(idx))==len(idx)==20
    win=min(idx,key=scores.__getitem__)
    best=np.minimum.accumulate([scores[i] for i in idx])
    vals[k]=[best[5],best[-1],best[-1]-min(scores),np.mean(best-min(scores)),int(win==order[0]),int(win in order[:10]),fresh[win],st.mean(table(s,win)[0]['val_bpb'] for s in [43,44]),*[len({plan['design'][i][a] for i in idx}) for a in KEYS]]
save('extra/trajectories','group arm seed '+' '.join(metrics),[[*a,s,*v] for (a,s),v in vals.items()])
rows=[]
for a in sorted(set(a for a,s in vals)):
    group=[v for (b,s),v in vals.items() if b==a]
    rows.append([*a,len(group),*np.mean(group,axis=0)])
save('extra/summary','group arm count '+' '.join(metrics),rows)
pairs=[]
for g1,g2 in [('named','step'),('named_gp','named'),('native','step')]:
    for a in variants['named'] if g1=='named' else EXTERNAL:
        pairs.append(((g1,a),(g2,a)))
pairs+=[(('named','evolve'),('named','fixed'))]+[(('named','evolve'),('named_gp',a)) for a in EXTERNAL]
save('extra/paired','group arm reference_group reference_arm metric N difference wins ties losses exact_p',[test(a,b,k) for a,b in pairs for k in [1,6,7]])
print(len(runs),'runs',sum(map(len,runs.values())),'queries')
