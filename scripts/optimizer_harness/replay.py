import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from statistics import mean

from oracle import dataset
from runtime import DATA
from search import BUDGET, BASELINES, Domain, blank, transition
from runtime import MODEL
from supplement import Named, VARIANTS


def read(name):
    with (DATA / name).open(encoding='utf8', newline='') as src:
        return list(csv.DictReader(src))


def key(r):
    return r['mode'],int(r['seed']),r['arm']


def check():
    for line in (DATA/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ')
        assert hashlib.sha256((DATA/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,name
    scores=dataset()
    rows=read('queries.csv')
    fixed={key(x):x for x in read('nominees.csv')}
    holds={int(r['index']):r for r in read('holdout_scores.csv')}
    lock=json.loads((DATA/'locked_nominees.json').read_text())
    assert set(holds)=={int(i) for i in lock['selections']}
    assert fixed=={key(x):{k:str(v) for k,v in x.items()} for x in lock['trajectories']}
    sizes=json.loads((DATA/'holdout.json').read_text())['files']
    w=[sizes[f'new{i}.txt']['bytes'] for i in range(1,9)]
    for i,r in holds.items():
        assert lock['selections'][str(i)]==r['model_sha256']
        assert abs(float(r['dev'])-scores[i])<1e-5
        val=math.fsum(float(r[f'block{k}'])*n for k,n in enumerate(w,1))/sum(w)
        assert math.isclose(val,float(r['fresh']),abs_tol=1e-12)
    events={(key(r),int(r['turn'])):r for r in read('policy_events.csv')}
    requests={(key(r),int(r['turn'])):r for r in read('inference.csv')}
    assert len(requests)==6760
    groups=defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    assert len(rows)==7560 and len(groups)==len(fixed)==378
    metrics=defaultdict(list)
    verified=0
    for k,group in groups.items():
        mode,seed,arm=k
        d=Named(seed,mode) if mode in VARIANTS else Domain(seed)
        history=[]
        state=blank()
        assert len(group)==BUDGET
        assert len({x['index'] for x in group})==BUDGET
        for t,r in enumerate(group,1):
            i=int(r['index'])
            assert t==int(r['turn']) and d.codes[i]==r['code']
            assert scores[i]==float(r['bpb'])
            if arm in BASELINES:
                assert d.propose_baseline(arm,history)==i
            else:
                query=d.task(arm,history,state)
                call=requests[k,t]
                assert call['model']==MODEL and int(call['decode_seed'])==query['seed']
                assert call['grammar_sha']==hashlib.sha256(query['grammar'].encode()).hexdigest()
                if mode=='native':
                    assert int(call['prior_receipts'])==t-1
                else:
                    assert call['user_prompt_sha']==hashlib.sha256(query['prompt'].encode()).hexdigest()
                idx,meta=d.parse(query,call['answer'])
                assert idx==i and meta==dict(prediction=r['prediction'],success=r['if_better'],failure=r['if_worse'])
                assert query['effective']==r['active']
                assert len(query['pool'])==int(r['pool_size']) and i in query['pool']
            old=min((a['bpb'] for a in history),default=None)
            history.append(dict(index=i,code=d.codes[i],bpb=scores[i],success=r['if_better'],failure=r['if_worse'],
                                improved=old is not None and scores[i]<old))
            assert float(r['best'])==min(z['bpb'] for z in history)
            state,event=transition(arm,seed,state,history)
            if event:
                rec=events[k,t]
                assert rec['decision']==event['action'] and rec['old']==event['old'] and rec['new']==event['new']
                verified+=1
        for t in (6,20):
            winner=min(history[:t],key=lambda z:z['bpb'])['index']
            assert winner==int(fixed[k][f'at{t}'])
        metrics[mode,arm].append((scores[winner],float(holds[winner]['fresh']),len({r['method'] for r in group})))
    assert verified==len(events)
    summary=read('summary.csv')
    assert len(summary)==len(metrics)
    for r in summary:
        points=metrics[r['mode'],r['arm']]
        assert int(r['n'])==len(points)
        for j,stat in enumerate(['bpb20','fresh','families']):
            assert math.isclose(mean(p[j] for p in points),float(r[stat]),abs_tol=1e-12)
    print(f'Validated {len(rows):,} decisions in {len(groups)} trajectories, {verified} rule events and {len(holds)} distinct finalists and references.')


if __name__=='__main__':
    check()
