"""Four-axis extension of Junzhe Li's b3882a3 optimizer benchmark."""
import os,sys,json,random,time,itertools,traceback
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from search import *
from runtime import SHARED,RUN,ROOT,sha,dump,MODEL,SHA,CLI,TOOLS,http
from bridge import make_server,propose,versions,SAMPLING
from filelock import FileLock,Timeout
def read(p):return json.loads(p.read_text())
plan=read(RUN/'plan.json')
arms=BASELINES+['fixed','evolve']+[a for a in CUSTOM if a not in ('fixed','evolve')]+EXTERNAL
out=RUN/'step'
specpath=RUN/'protocol.json'
def freeze():
    vs=versions(EXTERNAL)
    assert vs=={'codex':'0.177.1','pi':'1.6.0','opencode':'2.4.1','dsh':'0.2.1-rc.3','claude':'2.1.331','claw':'0.1.13'},vs
    assert sha(TOOLS/'qwen.gguf')==SHA
    spec=dict(source='junzhe/optimizer@b3882a3',training=42,transfer=[43,44],seeds=SEEDS,budget=20,
              primary=['evolve','fixed'],model=MODEL,sha=SHA,sampling=SAMPLING,versions=vs,arms=arms,
              codes='anonymized all four factors',anchors=0,cover=8,shortlist=16,
              evaluation='20-query nominees locked before fresh eight-block evaluation, no course confirm. Paired exact two-sided sign flip; other comparisons exploratory.',
              shared={f:sha(SHARED/f) for f in ('bridge.py','harness_worker.py','search_core.py','domains.json')},
              inputs={p.name:sha(p) for p in [RUN/'plan.json',RUN/'holdout.json',*[ROOT/f for f in ('study.py','search.py','bridge.py','harness_worker.py','runtime.py','train.py')]]})
    if specpath.exists():assert spec==read(specpath)
    else:dump(specpath,spec)
    print(vs)
def load42():
    rows=[read(RUN/'raw'/f'42-{i:02}.json') for i in range(72)]
    for i,r in enumerate(rows):
        assert r['status']=='ok' and r['config']==plan['design'][i] and r['seed']==42
    return [r['val_bpb'] for r in rows]
def update(d,a,h,state,i,scores,fields):
    assert 0<=i<72 and i not in {r['index'] for r in h}
    prev=h[-1]['best'] if h else None
    b=scores[i]
    h.append(dict(turn=len(h)+1,index=i,code=d.codes[i],bpb=b,best=b if prev is None else min(prev,b),
                  improved=prev is not None and b<prev,before=state,**fields))
    state,change=transition(a,d.seed,state,h)
    h[-1].update(after=state,change=change)
    return state
def trajectory(d,a,srv,scores,vs):
    path=out/f'{d.seed}-{a}.json'
    proof=sha(specpath)
    h=[]
    if path.exists():
        old=read(path)
        assert old['protocol']==proof and old['seed']==d.seed and old['arm']==a
        h=old['history']
    state=h[-1]['after'] if h else blank()
    while len(h)<20:
        if a in BASELINES:
            i=d.propose_baseline(a,h)
            fields=dict(effective='ANY')
        else:
            task=d.task(a,h,state)
            text,log=propose(srv,a,task,vs.get(a))
            i,fields=d.parse(task,text)
            fields.update(wire=log,effective=task['effective'],pool=task['pool'])
        state=update(d,a,h,state,i,scores,fields)
        dump(path,dict(protocol=proof,arm=a,seed=d.seed,history=h,nominee=min(h,key=lambda x:x['bpb'])['index']))
        if len(h)%10==0:print(time.ctime(),a,d.seed,len(h),h[-1]['best'],flush=True)
def main():
    if 'freeze' in sys.argv:return freeze()
    if 'probe' in sys.argv:
        srv=make_server()
        d=Domain(5120,plan['design'])
        h=[]
        state=blank()
        for t in range(4):
            task=d.task('evolve',h,state)
            answer,log=propose(srv,'evolve',task)
            i,fields=d.parse(task,answer)
            state=update(d,'evolve',h,state,i,[1.5]*72,fields)
            print(answer,state,flush=True)
        return
    spec=read(specpath)
    for name,digest in spec['shared'].items():assert digest==sha(SHARED/name)
    for name,digest in spec['inputs'].items():assert digest==sha((ROOT if name.endswith('.py') else RUN)/name)
    scores=load42()
    out.mkdir(exist_ok=True)
    base='base' in sys.argv
    srv=None if base else make_server()
    if not base:assert http('/props')['model_alias']==MODEL
    try:
        for a in arms:
            if base!=(a in BASELINES):continue
            for seed in SEEDS:
                try:
                    with FileLock(str(out/f'{seed}-{a}.lock'),timeout=0):
                        trajectory(Domain(seed,plan['design']),a,srv,scores,spec['versions'])
                except Timeout:continue
    finally:
        if srv:srv.shutdown()
if __name__=='__main__':main()
