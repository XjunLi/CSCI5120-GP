import csv
from collections import defaultdict
import hashlib
import itertools
import math
from pathlib import Path
import random
import string
import sys

import numpy as np

D = Path(__file__).resolve().parent
if str(D.parent) not in sys.path:
    sys.path.insert(0, str(D.parent))
from shared_harness.search_core import (
    BASELINES, BUDGET, CUSTOM, DOMAINS, EXTERNAL, POLICIES, SEEDS, SHORTLIST,
    SearchDomain, blank, fixed_seed, rule_names, update_rule,
)


CONFIG = DOMAINS["optimizer"]
ROUTES = rule_names(CONFIG)
DESIGN = D.parents[1] / 'results' / 'optimizer_harness' / 'design.csv'
PROFILE = {
 'reference':'default','long_decay':'decay75%','short_decay':'decay40%','wd095':'wd.095',
 'wd025':'wd.025','no_wd':'wd0','clip':'clip.3','momentum97':'momentum.97 / beta1 .9',
 'momentum99':'momentum.99 / beta1 .95','warmup':'warmup20','floor':'lr floor10%',
 'cosine':'cosine','split':'matrix decay80% aux40%','full08':'decay80%','two_thirds':'decay66.7%',
 'power':'power1.2','constant_wd':'constant wd','aux_beta':'aux beta1 .9','embed':'embed lr .7',
 'head':'head lr .008','aux_wd':'aux wd .001','tail_ema':'tail EMA','long_floor':'decay75% + floor10%',
 'long_wd095':'decay75% + wd.095','golf_mix':'decay75%,wd.095,clip.3,high momentum,aux beta1 .9,floor10%'
}


def transition(arm,seed,state,hist):
    return update_rule(arm,seed,state,hist,ROUTES)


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


class Domain(SearchDomain):
    config = CONFIG
    routes = ROUTES
    grammar = staticmethod(grammar)

    def __init__(self, seed, design=None):
        if design is None:
            with DESIGN.open(encoding="utf8", newline="") as f:
                design = list(csv.DictReader(f))
        if any(int(row.get("index", i)) != i for i,row in enumerate(design)):
            raise ValueError("Unexpected design index order")
        if {r["recipe"] for r in design} != set(PROFILE):
            raise ValueError("Unknown optimizer recipes")
        super().__init__(seed, design)

    def features(self):
        return np.array([[ord(c[0]), math.log(float(self.axes[1][c[1]])), ord(c[2])] for c in self.codes.values()])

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

    def kernel(self,obs):
        dif=self.X[:,None,:]-self.X[obs][None,:,:]
        opt=(dif[:,:,0]==0).astype(float)
        lr=np.exp(-0.5*(dif[:,:,1]/0.36)**2)
        setting=(dif[:,:,2]==0).astype(float)
        return .25*(opt+lr+setting+opt*lr*setting)
