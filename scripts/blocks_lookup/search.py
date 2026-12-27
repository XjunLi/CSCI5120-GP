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


CONFIG = DOMAINS["blocks"]
ROUTES = rule_names(CONFIG)
KEYS = CONFIG["fields"]


def transition(arm,seed,state,hist):
    return update_rule(arm,seed,state,hist,ROUTES)


def grammar(codes):
    choice=' | '.join('"'+c+'"' for c in sorted(codes))
    rules=' | '.join('"'+r+'"' for r in ROUTES)
    return ('root ::= choice " | " ("better" | "worse") " | " rule " | " rule\nchoice ::= '+choice+'\nrule ::= '+rules+'\n')


class Domain(SearchDomain):
    config = CONFIG
    routes = ROUTES
    grammar = staticmethod(grammar)

    def features(self):
        return np.array([[ord(c) for c in code] for code in self.codes.values()])

    def describe(self):
        return ('Select ONE untested 6-layer language model architecture to minimize the best development bits per byte (BPB, lower is better) in 20 queries. Each configuration trains for 730 updates on the same data stream. No outside tools. All 72 combinations exist. Each 4-character code specifies KV heads, attention window pattern, MLP and value embedding gate in order. Levels are anonymized.\n'
            'Output only CODE | better or worse than incumbent | rule if better | rule otherwise. Rules: ANY unrestricted, KV WIN MLP GATE vary only that field, LOCAL change one field, COVER least visited levels, MIX recombine top trials. Precommit both rules before feedback. The evaluator decides whether to apply them.\nObserved codes and BPB:\n')

    def kernel(self,obs):
        matches=(self.X[:,None,:]==self.X[obs][None,:,:]).astype(float)
        return (matches.sum(axis=2)+matches.prod(axis=2))/5
