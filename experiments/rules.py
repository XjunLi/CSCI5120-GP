"""Run the same rule-learning policy on optimizer or Transformer block scores."""
from http.client import HTTPConnection
import json
import re

from scripts.blocks_lookup import search as blocks
from scripts.optimizer_harness import search as optimizer
from lab.protocol import write

DOMAINS = {'optimizer': optimizer, 'blocks72': blocks}
SAMPLING = dict(temperature=0.6, top_p=0.9, top_k=20, min_p=0, repeat_penalty=1.0, max_tokens=52)


def make_domain(table, seed, named=False):
    domain = table['domain']
    if domain not in DOMAINS:
        raise ValueError('The rule experiment uses blocks72 or optimizer. Use program for other tables.')
    module = DOMAINS[domain]
    names = ['matrix_lr_scale' if k=='lr_scale' else k for k in table['axes']]
    design = [dict(zip(names, row['x'], strict=True)) for row in table['rows']]
    d = module.Domain(seed, design)
    if table['budget'] != module.BUDGET:
        raise ValueError('Rule experiments require the full 20-query protocol.')
    if table.get('provenance',{}).get('profile') == 'smoke':
        d.catalog = d.catalog.replace('730 updates', '8 CPU test updates')
    if named and domain == 'blocks72':
        legend = ' '.join(k+': '+', '.join(f'{x}={v}' for x,v in a.items())+'.' for k,a in zip(names,d.axes))
        d.catalog = d.catalog.replace('Levels are anonymized.',legend+' S means short and L means long. Keep using the four-character codes.')
    return module, d


def named_method(task, names):
    prompt, grammar = task['prompt'], task['grammar']
    for key, name in names.items():
        prompt = prompt.replace(f'{key}={name}',name)
        grammar = grammar.replace(f'"{key}"',json.dumps(name))
    prompt = re.sub(r'\b([A-E])([1-8])([A-Y])\b',lambda m:f'{names[m[1]]} {m[2]} {m[3]}',prompt)
    prompt = prompt.replace('Use letters and digits, not names.',
                            'Spell out the method, followed by one rate digit and one setting letter.')
    return dict(task,prompt=prompt,grammar=grammar)


def query_llama(task, port):
    messages = [dict(role='system',content='You are a machine learning researcher.'),
                dict(role='user',content=task['prompt'])]
    payload = dict(model='qwen3-4b', messages=messages, seed=task['seed'], grammar=task['grammar'],
                   stream=False, cache_prompt=True, **SAMPLING)
    conn = HTTPConnection('127.0.0.1',port,timeout=240)
    try:
        conn.request('POST','/v1/chat/completions',json.dumps(payload),{'Content-Type':'application/json'})
        res = conn.getresponse()
        data = res.read()
        if res.status != 200:
            raise RuntimeError(f'llama-server returned {res.status}: {data[:250]}')
        reply = json.loads(data)
    finally:
        conn.close()
    choice = reply['choices'][0]
    if choice['finish_reason']!='stop':
        raise ValueError('Truncated proposer output')
    return choice['message']['content'].strip()


def run(table, seed, arm, port, named, path, request=query_llama):
    module, d = make_domain(table, seed, named)
    if arm not in module.BASELINES + module.CUSTOM:
        raise ValueError(f'Unknown arm {arm}')
    state, history = module.blank(), []
    for turn in range(1,module.BUDGET+1):
        fields = {}
        if arm in module.BASELINES:
            i = d.propose_baseline(arm, history)
        else:
            task = d.task(arm,history,state)
            by_name = named and table['domain']=='optimizer'
            public = named_method(task,d.axes[0]) if by_name else task
            answer = request(public,port)
            raw = answer
            if by_name:
                name, rest = answer.split(' ',1)
                raw = {v:k for k,v in d.axes[0].items()}[name]+' '+rest
            i, fields = d.parse(task,raw)
            if i not in task['pool']:
                raise ValueError('Ineligible selection')
            fields.update(reply=answer,shortlist=task['pool'],effective=task['effective'])
        if i in {v['index'] for v in history}:
            raise ValueError('Duplicate choice')
        score = table['rows'][i]['y']
        previous = history[-1]['best'] if history else None
        row = dict(turn=turn,index=i,code=d.codes[i],bpb=score,
                   best=score if previous is None else min(previous,score),
                   improved=previous is not None and score<previous,before=state,**fields)
        history.append(row)
        state, change = module.transition(arm,seed,state,history)
        row.update(after=state,change=change)
        if change or turn==module.BUDGET:
            print(seed,arm,turn,f"best={row['best']:.6f}",state['active'],flush=True)
    write(path,dict(arm=arm,seed=seed,domain=table['domain'],named=named,rows=history,complete=True))
