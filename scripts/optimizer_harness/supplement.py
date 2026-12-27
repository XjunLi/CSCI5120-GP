import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path
import study
from study import ROOT,OUT,SPEC,Domain,sha,load,dump,now,versions,EXTERNAL,CUSTOM,SEEDS,BUDGET,make_server,MODEL,http
from runtime import RUN as RUN_DIR
from search import blank

SENS=RUN_DIR/'sensitivity'
CONFIG=SENS/'protocol.json'
VARIANTS={'named':EXTERNAL+CUSTOM,'named_gp':EXTERNAL}


class Named(Domain):
    def __init__(self,seed,variant):
        super().__init__(seed)
        self.variant=variant

    def task(self,arm,h,state):
        effective_arm='fixed' if self.variant=='named_gp' else arm
        t=super().task(effective_arm,h,state)
        prompt=t['prompt']
        g=t['grammar']
        names=self.axes[0]
        for k,v in names.items():
            prompt=prompt.replace(f'{k}={v}',v)
            g=g.replace(f'"{k}"',json.dumps(v))
        prompt=re.sub(r'\b([A-E])([1-8])([A-Y])\b',lambda m:f'{names[m[1]]} {m[2]} {m[3]}',prompt)
        prompt=prompt.replace('Use letters and digits, not names.',
                              'Spell out the method, followed by one rate digit and one setting letter.')
        return t|dict(prompt=prompt,grammar=g)

    def parse(self,task,text):
        name,rest=text.split(' ',1)
        aliases={v:k for k,v in self.axes[0].items()}
        return super().parse(task,aliases[name]+' '+rest)


def freeze_plan():
    main=load(SPEC)
    spec=dict(trigger='Exploratory follow-up after checking method coverage on seeds 5120 through 5123. Do not pool with the primary protocol.',
              primary=sha(SPEC),sources={f:sha(ROOT/f) for f in ('supplement.py',)},
              variants=VARIANTS,seeds=SEEDS,budget=BUDGET,model=MODEL,versions=main['versions'],
              change='named: replace the first alias only with its actual optimizer. Same ordering. Other two axes stay coded. named_gp: give each CLI the identical fixed LCB procedure and its own observations.',
              metrics='Paired changes in number of methods, mean best BPB at 20, and held-out scores. Named evolve versus fixed replicates the main contrast.',
              holdout='Lock development winners at 20 from both variants. Apply the same eight fresh blocks to them before seeing any held-out score.')
    if CONFIG.exists():
        assert spec=={k:v for k,v in load(CONFIG).items() if k!='created'}
    else:
        dump(CONFIG,spec|dict(created=now()))
    return spec


def run():
    spec=freeze_plan()
    assert http('/props')['model_alias']==MODEL
    vs=versions(EXTERNAL)
    assert vs==spec['versions'] and all(sha(p)==load(SPEC)['cli_sha'][k] for k,p in study.CLI.items())
    for name,digest in load(SPEC)['shared'].items():assert digest==sha(study.SHARED/name)
    for f in ['study.py','search.py','runtime.py','bridge.py']:
        assert sha(ROOT/f)==load(SPEC)['inputs'][f]
    study.SPEC=CONFIG
    server=make_server()
    try:
        for seed in SEEDS:
            order=EXTERNAL+CUSTOM
            random.Random(seed+701).shuffle(order)
            for arm in order:
                for variant in list(VARIANTS)[::1 if seed%2==0 else -1]:
                    if arm not in VARIANTS[variant]:
                        continue
                    study.OUT=SENS/variant
                    study.OUT.mkdir(parents=True,exist_ok=True)
                    study.one(arm,Named(seed,variant),server,vs)
    finally:
        server.shutdown()
        server.server_close()
    print('SENSITIVITY COMPLETE',now(),flush=True)


if __name__=='__main__':
    if '--freeze' in sys.argv:
        freeze_plan()
        print('Frozen',sha(CONFIG))
    else:
        run()
