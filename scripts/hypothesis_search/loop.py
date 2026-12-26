import argparse
import hashlib
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from policy import Program, gp_scores


VERSION = 'self-edit-2'
MODEL = 'Qwen3-4B-Instruct-2507-Q4_K_M'
ROOT = Path(__file__).resolve().parents[2]
SYSTEM = """You are an experimental scientist searching a finite grid of small Transformer training runs.
Minimize the best development bits per byte (BPB, lower is better). Each query evaluates ONE unused point.
Only reported measurements are evidence. Give short public research claims and test plans in English.
Write plain JSON matching the requested fields. Treat your prior notes as fallible, not as observations."""
API = """Write an executable ranking policy as ONE numeric Python expression, HIGHER gets priority.
It is evaluated on every unused candidate. Use the axis names below as variables, numeric or string.
Available statistics computed only on your observed history:
count(field), mean(field), low(field) give the visits, mean BPB and lowest BPB among observations matching this candidate on that axis.
These take bare axis names, optionally several for joint matches. With zero matches count is 0, mean and low return global observed mean.
same(field) and last(field) are 1 for a match to the best or latest design on these fields, 0 otherwise.
best and previous are BPB values. turn is the next query number.
Allowed: numeric constants, comparisons, + - * / **, and or not, abs, sqrt, log, exp, min(...), max(...), where(condition,a,b), and Python conditional expressions. For categories use field == 'label'. For a conditional write (a if condition else b). Never use 'then'. Avoid division by zero. No assignments, imports or indexing.
Keep the program compact, at most 550 characters. You decide how to rank points. You may copy your previous expression."""
SETTINGS = dict(temperature=.6,top_p=.9,top_k=20,min_p=0,repeat_penalty=1.0)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seed_for(*args):
    return int(digest(str(args).encode())[:8],16)%2147483647


def save(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')
    tmp.replace(path)


def ask(port,prompt,spec,seed,tokens):
    props={k:dict(type='string',**({'enum':v} if v else {'minLength':1})) for k,v in spec.items()}
    schema=dict(type='object',properties=props,required=list(props),additionalProperties=False)
    payload=dict(model='qwen3-4b',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=prompt)],
                 response_format={'type':'json_schema','json_schema':dict(name='research',strict=True,schema=schema)},
                 seed=seed,max_tokens=tokens,cache_prompt=True,**SETTINGS)
    body=json.dumps(payload).encode()
    http=HTTPConnection('127.0.0.1',port,timeout=240)
    start=time.monotonic()
    try:
        http.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'})
        r=http.getresponse()
        msg=r.read()
        if r.status!=200:
            raise RuntimeError((r.status,msg[:350]))
        result=json.loads(msg)
    finally:
        http.close()
    choice=result['choices'][0]
    txt=choice['message']['content']
    trace=dict(seed=seed,prompt_sha=digest(body),seconds=round(time.monotonic()-start,3),usage=result['usage'],raw=txt)
    try:
        val=json.loads(txt)
        if not all(isinstance(val[k],str) and val[k].strip() and (v is None or val[k] in v) for k,v in spec.items()):
            raise ValueError('missing or invalid fields')
    except (KeyError,TypeError,ValueError) as ex:
        trace['error']=str(ex)
        val=None
    return val,trace


def get_table(path):
    table=json.loads(path.read_text(encoding='utf8'))
    points=[tuple(r['x']) for r in table['rows']]
    assert len(set(points))==len(points) and 4<=table['budget']<=len(points)//2
    assert all(len(p)==len(table['axes']) for p in points)
    scores=[float(r['y']) for r in table['rows']]
    assert np.isfinite(scores).all() and min(scores)>0
    return table,points,scores


def describe(table,points):
    axes=table['axes']
    levels='\n'.join(k+' = '+', '.join(sorted(set(v))) for k,v in zip(axes,zip(*points)))
    desc=table['description']
    if table['domain']=='optimizer':
        import sys
        sys.path.insert(0,str(ROOT/'scripts/optimizer_harness'))
        from search import PROFILE
        desc+='\nTraining settings: '+', '.join(k+'='+v for k,v in PROFILE.items())
    return f"{desc}\nAxes in order and their possible values:\n{levels}\nBudget {table['budget']} distinct queries. Some combinations may be unavailable.\n"


def observed(h,points):
    lines=['Observed trials (axes in order, BPB, predicted improvement, actual improvement):']
    for i,r in enumerate(h):
        lines.append(f"{r['t']}. {', '.join(points[r['index']])} | {r['bpb']:.7f} | {r['prediction']} | {r['improved']}")
        if i>=len(h)-3 and r.get('hypothesis'):
            lines.append('Test: '+r['hypothesis']+' '+r.get('test',''))
            lines.append(f"Experiment selected at rank {r['rank']} of {len(r['shortlist'])}. Policy produced {r['score_levels']} distinct priorities for the remaining candidates.")
    winner=min(h,key=lambda r:r['bpb'])
    lines.append(f"Best so far: trial {winner['t']}, {winner['bpb']:.7f} BPB.")
    return '\n'.join(lines)


def plan_prompt(desc,h,points):
    prev=h[-1]
    return desc+API+'\n'+observed(h,points)+f"""
Current executable policy: {prev['program'] or 'None yet. Invent the first version.'}
Previous shortlist width: {prev.get('width','choose freely')}
Your editable instruction for how to revise your own search and review process:
{prev['instruction'] or 'Design your own revision method.'}
Review the last experiment against its prediction. Use actual measurements, distinguishing joint changes from single-variable effects.
Write fields in this order:
reflection: one short evidence-based assessment with a trial number and result.
hypothesis: one specific falsifiable prediction for the next experiment.
program: full ranking expression to run now.
width: integer string 1 through 16. Choose how many top candidates to offer. A width of 1 lets your program choose directly.
instruction: rewrite the instructions that YOUR NEXT VERSION will use to critique hypotheses, revise its program and update these instructions. Decide what to preserve or change. Use at most 55 words. Do not restate the task."""


def plan(port,desc,axes,points,h,seed):
    prompt=plan_prompt(desc,h,points)
    traces=[]
    pc=Program(axes,points,h)
    for retry in range(3):
        val,trace=ask(port,prompt,dict(reflection=None,hypothesis=None,program=None,width=[str(k) for k in range(1,17)],instruction=None),
                      seed_for(seed,len(h),'plan',retry),460)
        traces.append(trace)
        if val:
            try:
                pc.evaluate(val['program'])
                return val,traces
            except (TypeError,SyntaxError,ValueError,ArithmeticError,OverflowError) as e:
                trace['error']=str(e)[:150]
                problem=trace['error']
                expr=val['program']
                for j in range(3):
                    fix=(desc+API+'\nYour hypothesis: '+val['hypothesis']+'\nYour expression: '+expr[:550]+
                         '\nExecution failed: '+problem+'\nRepair only the executable expression. Preserve the intended comparison. '
                         'Use short valid Python, single quoted labels, no pseudocode. Replace unsupported functions with arithmetic on available inputs.')
                    edit,record=ask(port,fix,dict(program=None),seed_for(seed,len(h),'repair',retry,j),230)
                    record['purpose']='syntax repair'
                    traces.append(record)
                    if edit:
                        expr=edit['program']
                        try:
                            pc.evaluate(expr)
                            return dict(val,program=expr),traces
                        except (TypeError,SyntaxError,ValueError,ArithmeticError) as err:
                            problem=record['error']=str(err)[:150]
        prompt+='\nThe previous version failed validation. Write a different compact scoring expression and include all fields.'
    raise ValueError('No executable program after model repairs: '+json.dumps(traces))


def ranked(program,axes,points,h,order):
    observed_set={x['index'] for x in h}
    fit=Program(axes,points,h).evaluate(program)
    remaining=[i for i in order if i not in observed_set]
    return sorted(remaining,key=lambda i:-fit[i]),len(np.unique(fit[remaining]))


def select(port,desc,h,points,plan,active,shortlist,seed):
    options={str(i+1):index for i,index in enumerate(shortlist)}
    table='\n'.join(k+' = '+', '.join(points[i]) for k,i in options.items())
    prompt=desc+observed(h,points)+f"""
Review: {plan['reflection']}
Working hypothesis: {plan['hypothesis']}
Research instruction: {active['instruction']}
Active ranking expression: {active['program']}
Available experiments, highest program score first:
{table}
Select a test from this list. If the intended test is unavailable, formulate a testable alternative.
Return choice as an option number string, test as one sentence explaining the comparison and a predicted effect for this actual choice, then prediction as better or worse than the best BPB so far."""
    traces=[]
    for retry in range(2):
        val,trace=ask(port,prompt,dict(choice=list(options),test=None,prediction=['better','worse']),
                      seed_for(seed,len(h),'choice',retry),200)
        traces.append(trace)
        if val:
            return options[val['choice']],val,traces
    raise ValueError('No valid choice: '+json.dumps(traces))


def sample(port,desc,axes,points,h,arm,order,seed):
    draft,calls=plan(port,desc,axes,points,h,seed)
    initial=h[2] if len(h)>2 else draft
    active={'program':draft['program'] if arm=='rsi' else initial['program'],
            'instruction':draft['instruction'] if arm in ('rsi','memory') else initial['instruction']}
    k=int((draft if arm=='rsi' else initial)['width'])
    ranked_ids,levels=ranked(active['program'],axes,points,h,order)
    shortlist=ranked_ids[:k]
    shadow=ranked(initial['program'],axes,points,h,order)[0][:int(initial['width'])]
    idx,test,traces=select(port,desc,h,points,draft,active,shortlist,seed)
    return dict(index=idx,**test,**active,reflection=draft['reflection'],hypothesis=draft['hypothesis'],
                width=k,score_levels=levels,proposed_width=int(draft['width']),proposed_program=draft['program'],proposed_instruction=draft['instruction'],
                shortlist=shortlist,initial_policy_shortlist=shadow,rank=shortlist.index(idx)+1,
                outside_initial=idx not in shadow,calls=calls+traces)


def end_review(port,desc,h,points,seed):
    prompt=desc+observed(h,points)+'\nYour last research instruction: '+h[-1]['instruction']+"""
The query budget is exhausted. Assess the last prediction against the measured score. Summarize the best observed design and the evidence that changed your search method. Give a specific next hypothesis without claiming a new observation. One sentence per field."""
    val,tr=ask(port,prompt,dict.fromkeys(['last_result','finding','revision','next_hypothesis']),
               seed_for(seed,'review'),360)
    if not val:
        raise ValueError(str(tr))
    return dict(**val,trace=tr)


def run(path,out,arm,seed,port):
    table,points,y=get_table(path)
    d,axes,budget=table['domain'],table['axes'],table['budget']
    dest=out/d/str(seed)/(arm+'.json')
    meta=dict(version=VERSION,model=MODEL,table_sha256=digest(path.read_bytes()),seed=seed,domain=d,arm=arm,
              budget=budget,code_version=digest(Path(__file__).read_bytes()+Path(__file__).with_name('policy.py').read_bytes()))
    record=dict(**meta,rows=[],complete=False)
    if dest.exists():
        record=json.loads(dest.read_text(encoding='utf8'))
        if any(record[k]!=v for k,v in meta.items()):
            raise ValueError('Incompatible run '+str(dest))
        if record['complete']:
            return
    order=list(range(len(points)))
    random.Random(seed_for(d,seed,'order')).shuffle(order)
    history=record['rows']
    for q,e in enumerate(history):
        if e['t']!=q+1 or y[e['index']]!=e['bpb'] or e['index'] in [v['index'] for v in history[:q]]:
            raise ValueError('Invalid checkpoint')
    desc=describe(table,points)
    is_agent=arm in ('rsi','fixed','memory')
    while len(history)<budget:
        t=len(history)+1
        shared=dest.with_name('rsi.json')
        if is_agent and t==3 and arm!='rsi':
            if not shared.exists():
                raise ValueError('Run the common initial RSI proposal first')
            partner=json.loads(shared.read_text(encoding='utf8'))
            assert all(partner[k]==v for k,v in meta.items() if k!='arm')
            if len(partner['rows'])<3 or partner['rows'][:2]!=history:
                raise ValueError('RSI first decision unavailable')
            row=dict(partner['rows'][2],shared_initial=True)
        elif t<=2 or arm=='uniform' or arm=='gp':
            idx=order[t-1]
            if arm=='gp' and t>2:
                fit=gp_scores(axes,points,history)
                idx=max((i for i in order if i not in {x['index'] for x in history}),key=lambda i:fit[i])
            row=dict(index=idx,program='',instruction='',hypothesis='',reflection='',prediction='unknown')
        else:
            row=sample(port,desc,axes,points,history,arm,order,seed_for(d,seed))
        idx=row['index']
        if idx in {e['index'] for e in history}:
            raise ValueError('Repeated query')
        bp=y[idx]
        prior=history[-1]['best'] if history else math.inf
        row.update(t=t,x=list(points[idx]),bpb=bp,best=min(prior,bp),improved=bp<prior)
        history.append(row)
        save(dest,record)
        if is_agent:
            print(d,seed,arm,t,idx,round(bp,7),round(row['best'],7),flush=True)
    if is_agent:
        record['conclusion']=end_review(port,desc,history,points,seed)
    record['complete']=True
    save(dest,record)
    print('COMPLETE',d,seed,arm,history[-1]['best'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tables',type=Path,default=ROOT/'results/hypothesis_domains')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',default='5120:5130')
    p.add_argument('--domains',default='optimizer,schedule,text,depth')
    p.add_argument('--arms',default='uniform,gp,rsi,fixed,memory')
    p.add_argument('--port',type=int,default=18931)
    args=p.parse_args()
    seeds=range(*map(int,args.seeds.split(':'))) if ':' in args.seeds else list(map(int,args.seeds.split(',')))
    errors=[]
    for seed in seeds:
        for d in args.domains.split(','):
            for arm in args.arms.split(','):
                assert arm in ('uniform','gp','rsi','fixed','memory')
                try:
                    run(args.tables/(d+'.json'),args.out,arm,seed,args.port)
                except (ValueError,RuntimeError,OSError) as e:
                    print('FAILED',d,seed,arm,str(e)[:300],flush=True)
                    errors.append([d,seed,arm,str(e)])
                    save(args.out/'errors'/d/str(seed)/(arm+'.json'),errors[-1])
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
