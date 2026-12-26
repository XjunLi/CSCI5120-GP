import csv
from collections import Counter, defaultdict
import hashlib
import itertools
import math
from pathlib import Path
import random
import string
import numpy as np

D = Path(__file__).resolve().parent
BUDGET = 20
SEEDS = list(range(5120,5130))
EXTERNAL = ['codex','pi','opencode','dsh','claude','claw']
CUSTOM = ['plain','fixed','evolve','route_only','no_rollback','random_rules','blind']
BASELINES = ['uniform','evolution','gp_ei','gp_lcb']
ROUTES=['ANY','KV','WIN','MLP','GATE','LOCAL','COVER','MIX']
KEYS=['kv_heads','window_pattern','mlp','value_gate']
POLICIES = {'evolve','route_only','no_rollback','random_rules'}
SHORTLIST = {'fixed','evolve','no_rollback','random_rules'}


def fixed_seed(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8],16)%2147483647


def grammar(codes):
    choice=' | '.join('"'+c+'"' for c in sorted(codes))
    rules=' | '.join('"'+r+'"' for r in ROUTES)
    return ('root ::= choice " | " ("better" | "worse") " | " rule " | " rule\nchoice ::= '+choice+'\nrule ::= '+rules+'\n')
def blank():
    return dict(active='ANY',parent='ANY',stage='active',version=0)


def transition(arm,seed,state,hist):
    t=len(hist)
    if arm not in POLICIES or t%2 or t==BUDGET:
        return state,None
    last=hist[-1]
    win=last['improved']
    decision=dict(round=t,evidence=[t-1,t],old=state['active'],source='LLM')
    v=state['version']+1
    if state['stage']=='trial':
        improved=any(r['improved'] for r in hist[-2:])
        keep=improved or arm=='no_rollback'
        live=state['active'] if keep else state['parent']
        decision.update(action=('promote' if improved else 'force_keep') if keep else 'rollback',new=live)
        return dict(active=live,parent=live,stage='active',version=v),decision
    route=last['success'] if win else last['failure']
    if arm=='random_rules':
        route=random.Random(fixed_seed(seed,t,'rule')).choice(ROUTES)
        decision['source']='uniform'
    decision.update(action='trial',new=route,branch='success' if win else 'failure')
    return dict(active=route,parent=state['active'],stage='trial',version=v),decision


class Domain:
    def __init__(self,seed,design):
        self.seed=seed
        assert len(design)==72
        rnd=random.Random(seed)
        self.axes=[]
        for k,labels in zip(KEYS,['ABC','1234','XYZ','PQ']):
            names=sorted({r[k] for r in design})
            rnd.shuffle(names)
            self.axes.append(dict(zip(labels,names,strict=True)))
        inv=[{v:k for k,v in axis.items()} for axis in self.axes]
        self.codes={i:''.join(m[d[k]] for m,k in zip(inv,KEYS)) for i,d in enumerate(design)}
        self.index={v:k for k,v in self.codes.items()}
        assert len(self.index)==72
        self.order=list(self.codes)
        rnd.shuffle(self.order)
        self.tie={i:k for k,i in enumerate(self.order)}
        self.X=np.array([[ord(c) for c in code] for code in self.codes.values()])
        self.catalog=self.describe()

    def describe(self):
        return ('Select ONE untested 6-layer language model architecture to minimize the best development bits per byte (BPB, lower is better) in 20 queries. Each configuration trains for 730 updates on the same data stream. No outside tools. All 72 combinations exist. Each 4-character code specifies KV heads, attention window pattern, MLP and value embedding gate in order. Levels are anonymized.\n'
            'Output only CODE | better or worse than incumbent | rule if better | rule otherwise. Rules: ANY unrestricted, KV WIN MLP GATE vary only that field, LOCAL change one field, COVER least visited levels, MIX recombine top trials. Precommit both rules before feedback. The evaluator decides whether to apply them.\nObserved codes and BPB:\n')
    def routed(self,h,route):
        seen={r['index'] for r in h}
        avail=[i for i in self.order if i not in seen]
        if not h or route=='ANY':
            return avail,'ANY'
        champ=self.codes[min(h,key=lambda r:r['bpb'])['index']]
        counted=[Counter(self.codes[j][a] for j in seen) for a in range(4)]
        def distance(i):
            return [j for j,(a,b) in enumerate(zip(champ,self.codes[i])) if a!=b]
        if route in ('KV','WIN','MLP','GATE','LOCAL'):
            target={'KV':[0],'WIN':[1],'MLP':[2],'GATE':[3]}.get(route)
            chosen=[i for i in avail if (distance(i)==target if target else len(distance(i))==1)]
        elif route=='COVER':
            def cost(i):
                return sum(counted[j][v] * len(self.axes[j]) for j,v in enumerate(self.codes[i]))
            chosen=sorted(avail,key=cost)[:8]
        elif route=='MIX':
            elite=[self.codes[x['index']] for x in sorted(h,key=lambda r:r['bpb'])[:4]]
            chosen=[i for i in avail if all(any(c[j]==e[j] for e in elite)
                                            for c in (self.codes[i],) for j in range(4))]
        else:
            raise ValueError(route)
        return (chosen,route) if chosen else (avail,'ANY')

    def posterior(self,history):
        obs=np.array([x['index'] for x in history])
        y=np.array([x['bpb'] for x in history])
        y=(y-y.mean())/(y.std()+1.e-8)
        matches=(self.X[:,None,:]==self.X[obs][None,:,:]).astype(float)
        K=(matches.sum(axis=2)+matches.prod(axis=2))/5
        w=np.linalg.solve(K[obs]+np.eye(len(y))*.04,K.T)
        m=y@w
        sd=np.sqrt(np.maximum(1.-(K*w.T).sum(axis=1),1e-10))
        return m,sd,min(y)

    def propose_baseline(self,arm,h):
        avail,_=self.routed(h,'ANY')
        if arm=='uniform' or not h or (arm=='evolution' and len(h)<4):
            return avail[0]
        if arm=='evolution':
            tr=random.Random(fixed_seed(self.seed,len(h),'tournament'))
            pool=tr.sample(h[-8:],3)
            parent=min(pool,key=lambda r:r['bpb'])['code']
            subset=[i for i in avail if sum(a!=b for a,b in zip(self.codes[i],parent))==1]
            return tr.choice(subset or avail)
        m,sd,best=self.posterior(h)
        if arm=='gp_ei':
            z=(best-m)/sd
            cdf=.5*(1+np.fromiter((math.erf(t/math.sqrt(2)) for t in z),float))
            score=-((best-m)*cdf+sd*np.exp(-.5*z*z)/math.sqrt(2*math.pi))
        else:
            score=m-sd
        return min(avail,key=lambda j:score[j])

    def task(self,arm,h,state):
        t=len(h)+1
        blind=arm=='blind'
        pool,effective=self.routed(h,state['active'])
        if arm in SHORTLIST and h:
            m,sd,_=self.posterior(h)
            pool=sorted(pool,key=lambda i:m[i]-sd[i])[:16]
            pool.sort(key=self.tie.get)
        codes=[self.codes[j] for j in pool]
        prompt=self.catalog
        for entry in h:
            score='?' if blind else format(entry['bpb'],'.7f')
            prompt+=entry['code']+' '+score+'\n'
        if h and not blind:
            win=min(h,key=lambda x:x['bpb'])
            prompt+=f"Incumbent {win['code']} {win['bpb']:.7f}.\n"
        prompt+=f"Query {t}/20. Active rule {effective}. "
        if len(pool)<=120:
            prompt+='Allowed codes only: '+' '.join(codes)+'. '
        prompt+='Give one new code, prediction, success rule, failure rule.'
        return dict(prompt=prompt,grammar=grammar(codes),seed=fixed_seed(self.seed,t,'decode'),
                    effective=effective,pool=pool)

    def parse(self,task,text):
        act,pred,success,failure=text.split(' | ')
        code=act.replace(' ','')
        i=self.index[code]
        assert i in task['pool'] and pred in ('better','worse') and success in ROUTES and failure in ROUTES
        return i,dict(prediction=pred,success=success,failure=failure)
