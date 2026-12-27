import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
TABLE=REPO/'results/hypothesis_domains/optimizer.json'
SOURCE=REPO/'scripts/hypothesis_search'
sys.path.insert(0,str(SOURCE))
import loop

MODELS={'astra':'gpt-6.3-astra / medium / codex-exec','deepseek':'deepseek-flash / API / non-thinking'}
ARMS={'astra':('rsi','direct'),'deepseek':('rsi','fixed','memory')}
SEED=5120
PREFIX='\nNo tools, files or external information. Respond only with the requested JSON object.\n'


def check_source():
    if not __debug__:
        raise RuntimeError('Run Python without -O.')
    if loop.digest(TABLE.read_bytes())!='97769d215b2ca6c306f8ed73e8621dfd5f37ef5ce87b09b7e048173f70a34010':
        raise ValueError('Optimizer table mismatch.')
    code=(SOURCE/'loop.py').read_bytes()+(SOURCE/'policy.py').read_bytes()
    if loop.digest(code)!='fa2fc16bd7851cb01548bf0c822df2797da2a1e02cc811f2dfaeb2ca3f8c1482':
        raise ValueError('Archived search code mismatch.')


class Client:
    def __init__(self,provider,out,live=False):
        self.provider=provider
        self.out=out
        self.live=live
        self.records={}
        self.cache={}
        self.answers={}
        self.direct_calls=0
        if not live:
            for arm in ARMS[provider]:
                data=json.loads((REPO/'results/self_edit/records'/provider/(arm+'.json')).read_bytes())
                self.records[arm]=data
                calls=[c for row in data['rows'] for c in row.get('calls',[])]
                if 'conclusion' in data:
                    calls.append(data['conclusion']['trace'])
                for c in calls:
                    self.answers[c['prompt_sha']]=c

    def response(self,prompt,spec,seed=None,tokens=None):
        direct=seed is None
        msg=prompt if direct else loop.SYSTEM+PREFIX+prompt
        signature=hashlib.sha256((msg if direct else json.dumps(
            [msg,spec,seed,tokens],ensure_ascii=False)).encode()).hexdigest()
        if not self.live:
            if signature not in self.answers:
                raise ValueError('No archived reply for this prompt. No network fallback.')
            return self.answers[signature].copy()
        if signature in self.cache:
            return self.cache[signature].copy()
        if len(self.cache)>=(70 if self.provider=='astra' else 144):
            raise RuntimeError('Model call limit reached.')
        if self.provider=='astra':
            if direct and self.direct_calls>=22:
                raise RuntimeError('Direct-choice call limit reached.')
            if not direct and len(self.cache)>=48:
                raise RuntimeError('Program arm call limit reached.')
        if sum(c['usage'].get('output_tokens',c['usage'].get('completion_tokens',0))
               for c in self.cache.values())>=120000:
            raise RuntimeError('Output token limit reached.')
        import providers
        start=time.monotonic()
        if self.provider=='astra':
            raw,usage=providers.call_codex(msg,spec)
            self.direct_calls+=int(direct)
        else:
            raw,usage=providers.call_deepseek(loop.SYSTEM,prompt,spec,self.out,tokens)
        trace=dict(prompt_sha=signature,seconds=round(time.monotonic()-start,2),usage=usage,raw=raw)
        if not direct:
            trace['decode_seed_applied']=False
        self.cache[signature]=trace
        loop.save(self.out/'calls'/(signature+'.json'),trace)
        return trace.copy()

    def ask(self,port,prompt,spec,seed,tokens):
        trace=self.response(prompt,spec,seed,tokens)
        try:
            value=json.loads(trace['raw'])
            if set(value)!=set(spec) or not all(isinstance(value[k],str) and value[k].strip()
                    and (v is None or value[k] in v) for k,v in spec.items()):
                raise ValueError('Invalid response')
        except (ValueError,KeyError,TypeError):
            trace['error']='Fields must be nonempty strings within the allowed values.'
            value=None
        return value,trace


def direct_prompt(h,table,points):
    t=len(h)+1
    lines=['Observed trials (axes in order, BPB, predicted improvement, actual improvement):']
    for r in h:
        lines.append(f"{r['t']}. {', '.join(r['x'])} | {r['bpb']:.7f} | {r['prediction']} | {r['improved']}")
        if r['t']>len(h)-3 and r['hypothesis']:
            lines.append('Test: '+r['hypothesis']+' '+r['test'])
    winner=min(h,key=lambda r:r['bpb'])
    lines.append(f"Best so far: trial {winner['t']}, {winner['bpb']:.7f} BPB.")
    prompt=loop.SYSTEM+'\nNo tools, files or external information. Respond only with the requested JSON object.\n'+loop.describe(table,points)+'\n'+'\n'.join(lines)+f"""
Your editable instruction for reviewing observations and choosing experiments:
{h[-1]['instruction']}
Query {t} of 20. All axis combinations exist. Directly choose any ONE untested combination. You have no ranking program or shortlist.
reflection: assess the latest prediction against measurements, separating joint and single-variable effects.
hypothesis: a falsifiable hypothesis for the next experiment.
optimizer, lr_scale and recipe: the three exact field values of the chosen experiment.
test: a sentence explaining the comparison and its predicted effect for the chosen point.
prediction: better or worse than the current best BPB.
instruction: write your next research instruction in at most 55 words. Decide what to preserve or change."""
    return prompt


def run_direct(client,base,dest):
    table,points,ys=loop.get_table(TABLE)
    spec=dict(reflection=None,hypothesis=None,**{a:sorted({x[i] for x in points}) for i,a in enumerate(table['axes'])},
              test=None,prediction=['better','worse'],instruction=None)
    run=dict(model=base['model'],version='direct-1',table_sha256=base['table_sha256'],seed=SEED,budget=20,
             arm='direct',shared_prefix=3,rows=base['rows'][:3],complete=False)
    h=run['rows']
    while len(h)<20:
        seen={r['index'] for r in h}
        winner=min(h,key=lambda r:r['bpb'])
        prompt=direct_prompt(h,table,points)
        for retry in range(3):
            tr=client.response(prompt,spec)
            val=json.loads(tr['raw'])
            if set(val)!=set(spec) or not all(isinstance(val[k],str) and val[k].strip()
                    and (v is None or val[k] in v) for k,v in spec.items()):
                raise ValueError('Invalid direct choice.')
            x=tuple(val[a] for a in table['axes'])
            idx=points.index(x)
            if idx not in seen:
                break
            prompt+='\nAlready evaluated '+str(x)+'. Select an unused combination.'
        else:
            raise ValueError('Repeated choice.')
        score=ys[idx]
        h.append(dict(t=len(h)+1,index=idx,x=list(x),bpb=score,improved=score<winner['bpb'],
                      best=min(score,winner['bpb']),calls=[tr],**val))
        loop.save(dest,run)
    run['complete']=True
    loop.save(dest,run)


def run(provider,out,live=False):
    client=Client(provider,out,live)
    old_model,old_ask=loop.MODEL,loop.ask
    loop.MODEL=MODELS[provider]
    loop.ask=client.ask
    try:
        for arm in ARMS[provider]:
            dest=out/'runs'/'optimizer'/str(SEED)/(arm+'.json')
            if arm=='direct':
                run_direct(client,json.loads(dest.with_name('rsi.json').read_bytes()),dest)
            else:
                loop.run(TABLE,out/'runs',arm,SEED,0)
            result=json.loads(dest.read_bytes())
            if not live and result!=client.records[arm]:
                raise ValueError('Trajectory mismatch in '+provider+' '+arm)
            print(provider,arm,'queries',len(result['rows']),'best BPB',result['rows'][-1]['best'])
    finally:
        loop.MODEL,loop.ask=old_model,old_ask


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False,description='Replay archived replies by default. Live runs may incur charges.')
    parser.add_argument('--provider',choices=sorted(MODELS))
    parser.add_argument('--live',action='store_true',help='Request new provider responses. This may incur costs.')
    parser.add_argument('--out',type=Path,help='New directory outside the submission, required in live mode.')
    args=parser.parse_args()
    check_source()
    if args.live:
        if not args.provider or not args.out:
            parser.error('--live requires --provider and --out')
        dest=args.out.resolve()
        if dest.is_relative_to(REPO):
            parser.error('Choose a new output directory outside the extracted submission.')
        dest.mkdir(parents=True,exist_ok=False)
        run(args.provider,dest,live=True)
    else:
        if args.out is not None:
            parser.error('--out applies only to --live')
        with tempfile.TemporaryDirectory() as scratch:
            for name in ([args.provider] if args.provider else MODELS):
                run(name,Path(scratch)/name)
        print('Offline replay matched all selected records.')


if __name__=='__main__':
    main()
