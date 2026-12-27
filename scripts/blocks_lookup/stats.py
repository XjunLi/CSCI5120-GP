from verify import *
fresh={int(r['index']):float(r['fresh']) for r in csv.DictReader(open(RUN/'holdout_scores.csv'))}
scores=load42()
order=sorted(range(72),key=scores.__getitem__)
rows=[]
armscores={}
for a in arms:
    values=[]
    for s in SEEDS:
        r=read(out/f'{s}-{a}.json')
        i=r['nominee']
        hist=r['history']
        v=[hist[5]['best'],scores[i],scores[i]-min(scores),st.mean(x['best']-min(scores) for x in hist),int(i in order[:10]),int(i==order[0]),fresh[i],st.mean(table(seed,i)[0]['val_bpb'] for seed in (43,44))]
        rows.append([s,a,i,*v])
        values.append(v)
    armscores[a]=np.array(values)
fields='best6 best20 regret20 average_regret hit10 hit1 fresh transfer'
save('trajectories','seed arm index '+fields,rows)
save('summary','arm '+fields,[[a,*x.mean(0)] for a,x in armscores.items()])
flips=np.array(list(itertools.product([-1,1],repeat=10)))
draws=np.random.default_rng(5120).integers(0,10,(50000,10))
pairs=[]
for a in arms:
    if a=='evolve':continue
    for key in ['best20','fresh','transfer']:
        j=fields.split().index(key)
        delta=(armscores['evolve']-armscores[a])[:,j]
        p=(np.abs(flips@delta/10)>=abs(delta.mean())-1e-12).mean()
        bounds=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        pairs.append(['evolve',a,key,delta.mean(),sum(delta<0),sum(delta==0),sum(delta>0),*bounds,p])
save('paired','arm reference metric mean_difference wins ties losses ci025 ci975 exact_p',pairs)
print('verified',len(rows),'runs')
