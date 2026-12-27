from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np


DOMAINS = json.loads(Path(__file__).with_name("domains.json").read_text(encoding="utf8"))
BUDGET = 20
SEEDS = list(range(5120,5130))
EXTERNAL = ['codex','pi','opencode','dsh','claude','claw']
CUSTOM = ['plain','fixed','evolve','route_only','no_rollback','random_rules','blind']
BASELINES = ['uniform','evolution','gp_ei','gp_lcb']
POLICIES = {'evolve','route_only','no_rollback','random_rules'}
SHORTLIST = {'fixed','evolve','no_rollback','random_rules'}


def fixed_seed(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8],16)%2147483647


def blank():
    return dict(active='ANY',parent='ANY',stage='active',version=0)


def update_rule(arm,seed,state,hist,routes):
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
        route=random.Random(fixed_seed(seed,t,'rule')).choice(routes)
        decision['source']='uniform'
    decision.update(action='trial',new=route,branch='success' if win else 'failure')
    return dict(active=route,parent=state['active'],stage='trial',version=v),decision


def rule_names(config):
    return ["ANY", *config["single_axis_rules"], "LOCAL", "COVER", "MIX"]


class SearchDomain:
    def __init__(self, seed, design):
        self.seed = seed
        self.design = design
        self.axes = []
        rnd = random.Random(seed)
        fields = self.config["fields"]
        for field, symbols in zip(fields, self.config["symbols"], strict=True):
            levels = sorted({r[field] for r in design})
            rnd.shuffle(levels)
            self.axes.append(dict(zip(symbols, levels, strict=True)))
        inverse = [{v:k for k,v in axis.items()} for axis in self.axes]
        self.codes = {i:"".join(m[row[field]] for m,field in zip(inverse,fields))
                      for i,row in enumerate(design)}
        self.index = {code:i for i,code in self.codes.items()}
        if len(self.index) != len(design) or len(design) != math.prod(map(len,self.axes)):
            raise ValueError("Expected a complete grid of distinct configurations")
        self.order = list(self.codes)
        rnd.shuffle(self.order)
        self.tie = {i:k for k,i in enumerate(self.order)}
        self.X = self.features()
        self.catalog = self.describe()

    def routed(self, h, route):
        seen = {r["index"] for r in h}
        avail = [i for i in self.order if i not in seen]
        if not h or route == "ANY":
            return avail, "ANY"
        champ = self.codes[min(h,key=lambda r:r["bpb"])["index"]]
        singles = self.config["single_axis_rules"]
        if route in singles or route == "LOCAL":
            target = None if route == "LOCAL" else singles.index(route)
            def matches(i):
                diff = [j for j,(a,b) in enumerate(zip(champ,self.codes[i])) if a != b]
                return len(diff) == 1 and (target is None or diff[0] == target)
            chosen = [i for i in avail if matches(i)]
        elif route == "COVER":
            counts = [Counter(self.codes[i][k] for i in seen) for k in range(len(self.axes))]
            def cost(i):
                return sum(counts[j][v] * len(self.axes[j]) for j,v in enumerate(self.codes[i]))
            chosen = sorted(avail, key=cost)[:self.config["coverage_count"]]
        elif route == "MIX":
            elite = [self.codes[r["index"]] for r in sorted(h,key=lambda r:r["bpb"])[:4]]
            levels = list(zip(*elite))
            chosen = [i for i in avail if all(v in levels[j] for j,v in enumerate(self.codes[i]))]
        else:
            raise ValueError(route)
        return (chosen,route) if chosen else (avail,"ANY")

    def posterior(self,history):
        obs=np.array([x['index'] for x in history])
        y=np.array([x['bpb'] for x in history])
        y=(y-y.mean())/(y.std()+1.e-8)
        K=self.kernel(obs)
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
        prompt+=f"Query {t}/{BUDGET}. Active rule {effective}. "
        if len(pool)<=120:
            prompt+='Allowed codes only: '+' '.join(codes)+'. '
        prompt+='Give one new code, prediction, success rule, failure rule.'
        return dict(prompt=prompt,grammar=self.grammar(codes),seed=fixed_seed(self.seed,t,'decode'),
                    effective=effective,pool=pool)

    def parse(self,task,text):
        act,pred,success,failure=text.split(' | ')
        code=act.replace(' ','')
        i=self.index[code]
        assert i in task['pool'] and pred in ('better','worse') and success in self.routes and failure in self.routes
        return i,dict(prediction=pred,success=success,failure=failure)
