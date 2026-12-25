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
DESIGN = D.parents[1] / 'results' / 'optimizer_harness' / 'design.csv'
BUDGET = 20
SEEDS = list(range(5120,5130))
EXTERNAL = ['codex','pi','opencode','dsh','claude','claw']
CUSTOM = ['plain','fixed','evolve','route_only','no_rollback','random_rules','blind']
BASELINES = ['uniform','evolution','gp_ei','gp_lcb']
ROUTES = ['ANY','OPT','RATE','SET','LOCAL','COVER','MIX']
PROFILE = {
 'reference':'default','long_decay':'decay75%','short_decay':'decay40%','wd095':'wd.095',
 'wd025':'wd.025','no_wd':'wd0','clip':'clip.3','momentum97':'momentum.97 / beta1 .9',
 'momentum99':'momentum.99 / beta1 .95','warmup':'warmup20','floor':'lr floor10%',
 'cosine':'cosine','split':'matrix decay80% aux40%','full08':'decay80%','two_thirds':'decay66.7%',
 'power':'power1.2','constant_wd':'constant wd','aux_beta':'aux beta1 .9','embed':'embed lr .7',
 'head':'head lr .008','aux_wd':'aux wd .001','tail_ema':'tail EMA','long_floor':'decay75% + floor10%',
 'long_wd095':'decay75% + wd.095','golf_mix':'decay75%,wd.095,clip.3,high momentum,aux beta1 .9,floor10%'
}
POLICIES = {'evolve','route_only','no_rollback','random_rules'}
SHORTLIST = {'fixed','evolve','no_rollback','random_rules'}


def fixed_seed(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8],16)%2147483647


def grammar(codes):
    tree=defaultdict(lambda:defaultdict(list))
    for o,r,p in sorted(codes):
        tree[o][r].append(p)
    expr=[]
    for o,rs in tree.items():
        right=' | '.join(f'" {r} " [{"".join(ps)}]' for r,ps in rs.items())
        expr.append(f'"{o}" ({right})')
    branches=' | '.join('"'+r+'"' for r in ROUTES)
    return ('root ::= choice " | " ("better" | "worse") " | " rule " | " rule\nchoice ::= '
            +' | '.join(expr)+'\nrule ::= '+branches+'\n')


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
    def __init__(self,seed):
        self.seed=seed
        with DESIGN.open(encoding='utf8') as f:
            self.design=list(csv.DictReader(f))
        assert len(self.design)==1000 and set(d['recipe'] for d in self.design)==set(PROFILE)
        self.axes=[]
        rnd=random.Random(seed)
        for k,labels in [('optimizer','ABCDE'),('matrix_lr_scale','12345678'),('recipe',string.ascii_uppercase[:25])]:
            names=sorted({d[k] for d in self.design})
            rnd.shuffle(names)
            self.axes.append(dict(zip(labels,names,strict=True)))
        inv=[{v:k for k,v in axis.items()} for axis in self.axes]
        self.codes={int(d['index']):''.join(m[d[k]] for m,k in zip(inv,('optimizer','matrix_lr_scale','recipe'))) for d in self.design}
        self.index={v:k for k,v in self.codes.items()}
        assert len(self.index)==1000
        self.order=list(self.codes)
        rnd.shuffle(self.order)
        self.tie={i:k for k,i in enumerate(self.order)}
        self.X=np.array([[ord(c[0]), math.log(float(self.axes[1][c[1]])), ord(c[2])] for c in self.codes.values()])
        self.catalog=self.describe()

    def describe(self):
        a,b,c=self.axes
        methods=', '.join(k+'='+v for k,v in a.items())
        rates=', '.join(k+'='+v for k,v in b.items())
        sets=', '.join(k+'='+PROFILE[v] for k,v in c.items())
        return (
            "Choose ONE untested optimizer configuration to minimize the best development bits/byte (BPB, lower is better) within 20 evaluations. "
            "Train a 6-layer LM from scratch, 730 updates, same data stream. No outside information or tools. "
            "All 5 x 8 x 25 combinations exist. Each code has METHOD, RATE MULTIPLIER and SETTING.\n"
            f"Methods: {methods}. muon_ns uses Newton-Schulz, muon_polar uses Polar Express, muon_row adds row normalization, normuon adds variance normalization. Auxiliary groups use AdamW.\n"
            f"Rate multipliers: {rates}. Multiply .04 for Muon or .001 for AdamW.\n"
            f"Settings: {sets}. Default: linear decay over last 50%, wd .2 falling linearly, no floor, no clipping.\n"
            "Use evidence to balance exploration, controlled tests and refinement. Output only: METHOD RATE SETTING | better or worse than the incumbent | rule if better | rule otherwise. "
            "Precommit the two rules before seeing the score. Rules: ANY unrestricted, OPT change only method, RATE change only multiplier, SET change only setting, LOCAL change any one field, COVER least tested levels, MIX recombine strong trials. The evaluator decides whether to activate a rule. Use letters and digits, not names.\n"
            "Observations in order (code, BPB):\n")

    def routed(self,h,route):
        seen={r['index'] for r in h}
        avail=[i for i in self.order if i not in seen]
        if not h or route=='ANY':
            return avail,'ANY'
        champ=self.codes[min(h,key=lambda r:r['bpb'])['index']]
        counted=[Counter(self.codes[j][a] for j in seen) for a in range(3)]
        def distance(i):
            return [j for j,(a,b) in enumerate(zip(champ,self.codes[i])) if a!=b]
        if route in ('OPT','RATE','SET','LOCAL'):
            target={'OPT':[0],'RATE':[1],'SET':[2]}.get(route)
            chosen=[i for i in avail if (distance(i)==target if target else len(distance(i))==1)]
        elif route=='COVER':
            def cost(i):
                return sum(counted[j][v] * len(self.axes[j]) for j,v in enumerate(self.codes[i]))
            chosen=sorted(avail,key=cost)[:100]
        elif route=='MIX':
            elite=[self.codes[x['index']] for x in sorted(h,key=lambda r:r['bpb'])[:4]]
            chosen=[i for i in avail if all(any(c[j]==e[j] for e in elite)
                                            for c in (self.codes[i],) for j in range(3))]
        else:
            raise ValueError(route)
        return (chosen,route) if chosen else (avail,'ANY')

    def posterior(self,history):
        obs=np.array([x['index'] for x in history])
        y=np.array([x['bpb'] for x in history])
        y=(y-y.mean())/(y.std()+1.e-8)
        dif=self.X[:,None,:]-self.X[obs][None,:,:]
        opt=(dif[:,:,0]==0).astype(float)
        lr=np.exp(-0.5*(dif[:,:,1]/0.36)**2)
        setting=(dif[:,:,2]==0).astype(float)
        K=.25*(opt+lr+setting+opt*lr*setting)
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
