from study import *
from runtime import BASE
from lab.protocol import identity,baseline
import statistics as st
def table(s,i):
    p=RUN/'raw'/f'{s}-{i:02}.json'
    x=read(p)
    model=(p if x['origin']=='new' else BASE/x['origin']).with_suffix('.ptz')
    return x,model

def save(name,labels,rows):
    with (RUN/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(labels.split())
        w.writerows(rows)

def grid():
    rows=[]
    stats=[]
    for i,cfg in enumerate(plan['design']):
        values=[]
        sizes=[]
        durations=[]
        for s in (42,43,44):
            x,p=table(s,i)
            assert x['seed']==s and x['index']==i and x['config']==cfg and x['plan']==identity(plan)
            assert x['status']=='ok' and x['steps']==730 and x['tokens']==23920640 and x['artifact_bytes']<=16000000
            assert sha(p)==x['model_sha256']
            values.append(x['val_bpb'])
            sizes.append(x['artifact_bytes'])
            durations.append(x['training_seconds'])
            rows.append([i,s,*[cfg[k] for k in KEYS],x['parameters'],values[-1],sizes[-1],durations[-1],x['steps'],x['tokens'],x['origin'],x['model_sha256']])
        stats.append([i,*[cfg[k] for k in KEYS],*values,st.mean(values),st.stdev(values),x['parameters'],max(sizes),st.mean(durations)])
    save('measurements','index seed kv_heads window_pattern mlp value_gate params bpb bytes seconds steps tokens origin sha256',rows)
    save('grid','index kv_heads window_pattern mlp value_gate seed42 seed43 seed44 mean_bpb sd params max_bytes seconds',sorted(stats,key=lambda r:r[8]))
    print('verified table',len(rows),'runs, reused',sum(r[-2]!='new' for r in rows),'max bytes',max(r[8] for r in rows))

def replay():
    proof=sha(specpath)
    scores=load42()
    selected={'default':plan['design'].index(baseline('team')),'oracle42':int(np.argmin(scores))}
    queries=[]
    for seed in SEEDS:
        d=Domain(seed,plan['design'])
        for a in arms:
            run=read(out/f'{seed}-{a}.json')
            assert run['protocol']==proof and run['seed']==seed and run['arm']==a and len(run['history'])==20
            h=[]
            state=blank()
            for r in run['history']:
                fields=dict(effective='ANY')
                if a in BASELINES:i=d.propose_baseline(a,h)
                else:
                    t=d.task(a,h,state)
                    log=r['wire']
                    assert log['sent_tools']==0 and log['model']==MODEL and log['seed']==t['seed']
                    assert log['input_digest']==hashlib.sha256(t['prompt'].encode()).hexdigest()
                    if a in EXTERNAL:assert log['native_version']==read(specpath)['versions'][a]
                    i,fields=d.parse(t,log['answer'])
                    fields.update(wire=log,effective=t['effective'],pool=t['pool'])
                state=update(d,a,h,state,i,scores,fields)
                assert r==h[-1]
                queries.append([seed,a,len(h),i,r['code'],r['bpb'],r['best'],r['effective'],r.get('prediction'),r.get('success'),r.get('failure'),r['after']['active'],(r.get('change') or {}).get('action')])
            assert run['nominee']==min(h,key=lambda x:x['bpb'])['index']
            selected[f'{seed}-{a}']=run['nominee']
            if a in ('fixed','evolve'):selected[f'{seed}-{a}-6']=min(h[:6],key=lambda x:x['bpb'])['index']
    lock=RUN/'locked.json'
    obj=dict(protocol=proof,nominees=selected,models={str(i):table(42,i)[0]['model_sha256'] for i in sorted(set(selected.values()))})
    if lock.exists():assert read(lock)==obj
    else: dump(lock,obj)
    save('queries','seed arm turn index code bpb best route prediction success failure after decision',queries)
    print('replayed',len(queries),'queries;',len(obj['models']),'unique locked')
if __name__=='__main__':
    grid()
    if '--grid' not in sys.argv:replay()
