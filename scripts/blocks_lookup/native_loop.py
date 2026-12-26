import os
import json
import sys
from contextlib import nullcontext
from pathlib import Path
import subprocess
import time
import tempfile
from sessions import cli_tool, open_server, toolnames
from runtime import RUN, ROOT, MODEL, dump, sha
from bridge import Handler, generate, versions, chat, anthropic, responses, hashtext
from search import Domain, EXTERNAL, BUDGET, SEEDS, blank
from study import plan,load42,read as load,specpath as SPEC
from contextlib import contextmanager
now=time.ctime
@contextmanager
def oracle():
    table=load42()
    seen=set()
    def query(idx,t):
        assert idx not in seen and t==len(seen)+1 and t<=20
        seen.add(idx)
        return {'val_bpb':table[idx]}
    yield query

NATIVE=RUN/"extra"/'native'
NATIVE_SEEDS=SEEDS[:3]


def msgtext(obj):
    if isinstance(obj,str):
        return obj
    if isinstance(obj,list):
        return '\n'.join(msgtext(x) for x in obj)
    if obj.get('type')=='tool_use':
        return obj['input'].get('proposal','')
    if obj.get('type')=='function_call':
        return json.loads(obj['arguments']).get('proposal','')
    if obj.get('tool_calls'):
        return '\n'.join(json.loads(x['function']['arguments']).get('proposal','') for x in obj['tool_calls'])
    for k in ('text','content','output'):
        if obj.get(k):
            return msgtext(obj[k])
    return ''


def messages(b,s):
    items=[]
    sysmsg=b.get('instructions') or b.get('system')
    if sysmsg:
        items.append(dict(role='system',content=sysmsg))
    items+=b.get('input') or b.get('messages') or []
    result=[]
    for x in items:
        role=x.get('role','assistant' if x.get('type')=='function_call' else 'user')
        role={'developer':'system','tool':'user'}.get(role,role)
        content=msgtext(x)
        for part in (str(s.work),s.work.as_posix(),str(s.work).replace(chr(92),chr(92)*2),s.key):
            content=content.replace(part,'WORKSPACE')
        if content:
            result.append(dict(role=role,content=content))
    return result


def response_items(path,raw,tool,namespaced):
    packed=raw['choices'][0]['message']['content']
    u=raw['usage']
    key='call_'+raw['id'][-16:]
    args={'proposal':packed}
    if path=='/v1/messages':
        _,base=anthropic(raw)
        chunk=dict(type='tool_use',id=key,name=tool,input=args)
        frames=[base[0],dict(type='content_block_start',index=0,content_block=chunk|dict(input={})),
                dict(type='content_block_delta',index=0,delta=dict(type='input_json_delta',partial_json=json.dumps(args))),
                dict(type='content_block_stop',index=0),dict(type='message_delta',
                     delta=dict(stop_reason='tool_use',stop_sequence=None),usage=dict(output_tokens=u['completion_tokens'])),
                dict(type='message_stop')]
        res=base[0]['message']|dict(content=[chunk],stop_reason='tool_use',
                usage=dict(input_tokens=u['prompt_tokens'],output_tokens=u['completion_tokens']))
        return res,frames
    if path=='/v1/responses':
        res,base=responses(raw)
        fn=dict(type='function_call',id='fc_'+key,call_id=key,name=tool,status='completed',arguments=json.dumps(args))
        if namespaced:
            fn.update(namespace='mcp__golf')
        res=res|dict(output=[fn])
        frames=base[:2]+[dict(type='response.output_item.added',output_index=0,item=fn|dict(status='in_progress',arguments='')),
                dict(type='response.function_call_arguments.delta',item_id=fn['id'],output_index=0,delta=fn['arguments']),
                dict(type='response.function_call_arguments.done',item_id=fn['id'],output_index=0,arguments=fn['arguments'],name=tool),
                dict(type='response.output_item.done',output_index=0,item=fn),
                dict(type='response.completed',response=res)]
        return res,[v|dict(sequence_number=i) for i,v in enumerate(frames)]
    fn=dict(id=key,type='function',function=dict(name=tool,arguments=json.dumps(args)))
    msg=dict(role='assistant',content=None,tool_calls=[fn])
    body={k:raw[k] for k in ('id','created','model')}
    def chunk(delta,finish=None):
        return body|dict(object='chat.completion.chunk',choices=[dict(index=0,delta=delta,finish_reason=finish)])
    return raw|dict(choices=[dict(index=0,message=msg,finish_reason='tool_calls')]),[
        chunk(dict(role='assistant',tool_calls=[fn|dict(index=0)])),chunk({},'tool_calls')|dict(usage=u)]


def frame(text,turn):
    return dict(id=f'chatcmpl-opt-{turn:012d}',created=int(time.time()),object='chat.completion',model=MODEL,
                choices=[dict(index=0,message=dict(role='assistant',content=text),finish_reason='stop')],
                usage=dict(prompt_tokens=0,completion_tokens=0,total_tokens=0,prompt_tokens_details=dict(cached_tokens=0)))


def process_turn(s,path,b):
    names=toolnames(b)
    msgs=messages(b,s)
    t=len(s.hist)
    assert any(s.prompt in m['content'].replace('\r','') for m in msgs),('missing catalog',t)
    if t:
        assert any(s.last_receipt in m['content'] for m in msgs), ('missing receipt',t,[m['role'] for m in msgs][-6:])
    if t==s.budget:
        s.received=t
        finish={'/v1/messages':anthropic,'/v1/responses':responses,'/v1/chat/completions':chat}[path]
        return finish(frame('Budget exhausted.',t+1))
    namespaced='mcp__golf' in names
    if namespaced:
        ns=next(x for x in b['tools'] if x.get('name')=='mcp__golf')
        assert 'evaluate' in [a['name'] for a in ns['tools']]
        tool='evaluate'
    else:
        tool=next((n for n in names if n.endswith('evaluate') and 'golf' in n),None)
        assert tool,('missing tool',names)
    if s.waiting is not None:
        raise RuntimeError('pending MCP score not collected')
    log=dict(path=path,tool=tool,prior_results=t,received_last=t>0,
             observations_in_context=sum(any(r['receipt'] in m['content'] for m in msgs) for r in s.hist))
    task=s.domain.task('plain',s.hist,blank())
    task.update(prompt=s.prompt)
    if s.test:
        code=s.domain.codes[task['pool'][0]]
        raw=frame(' '.join(code)+' | better | ANY | KV',t+1)
    else:
        raw=generate(msgs,task,log)
    text=raw['choices'][0]['message']['content']
    idx,meta=s.domain.parse(task,text)
    s.waiting=dict(index=idx,code=s.domain.codes[idx],proposal=text,wire=log,**meta)
    return response_items(path,raw,tool,namespaced)


def score_one(s,body):
    assert len(s.hist)<s.budget and s.waiting and body=={'proposal':s.waiting['proposal']}
    t=len(s.hist)+1
    val=(1.50+t*.001 if s.test else s.scorer(s.waiting['index'],t)['val_bpb'])
    best=min([r['bpb'] for r in s.hist]+[val])
    receipt=f"Trial {t}: {s.waiting['code']} BPB={val:.7f}"
    row=s.waiting|dict(turn=t,bpb=val,best=best,receipt=receipt,elapsed=time.perf_counter()-s.started)
    s.hist.append(row)
    s.waiting=None
    s.last_receipt=receipt
    if not s.test:
        dump(s.outfile,dict(arm=s.arm,seed=s.domain.seed,complete=False,history=s.hist))
    return receipt+f". Best {best:.7f}. Remaining {s.budget-t}. "+('Select one more untested code with the prediction and both rules.' if t<s.budget else 'End.')


class NativeHandler(Handler):
    def do_POST(self):
        s=self.server
        try:
            b=self.parse_body()
            path=self.path.split('?')[0]
            if path=='/score/'+s.key:
                result=score_one(s,b)
                return self.send_data(result,'text/plain')
            if path=='/v1/messages/count_tokens':
                return self.send_data(dict(input_tokens=sum(len(m['content']) for m in messages(b,s))//4))
            assert path in ('/v1/responses','/v1/chat/completions','/v1/messages'),path
            body,events=process_turn(s,path,b)
            if not b.get('stream'):
                return self.send_data(body)
            parts=[]
            for item in events:
                label='event: '+item['type']+'\n' if 'type' in item else ''
                parts.append(label+'data: '+json.dumps(item)+'\n\n')
            if path=='/v1/chat/completions':
                parts.append('data: [DONE]\n\n')
            return self.send_data(''.join(parts),'text/event-stream')
        except Exception as ex:
            s.errors.append(repr(ex)[:230])
            return self.send_data(dict(error=dict(message='Tool transport rejected')),status=400)


def run(arm,d,test):
    dest=NATIVE/str(d.seed)/f'{arm}.json'
    if not test and dest.exists():
        prev=load(dest)
        if prev.get('complete'):
            return
        raise RuntimeError(f'Incomplete session at {dest}')
    s=open_server(NativeHandler)
    s.arm=arm
    s.test=test
    s.domain=d
    s.budget=BUDGET
    s.hist=[]
    s.errors=[]
    s.received=0
    s.waiting=None
    s.outfile=dest
    s.prompt=(d.catalog+'Use the golf evaluate tool repeatedly. Start with any one new code. Use only this tool. Return a single formatted proposal each turn.')
    try:
        with tempfile.TemporaryDirectory(prefix='opt-session-',ignore_cleanup_errors=True) as folder,(nullcontext() if test else oracle()) as scorer:
            s.scorer=scorer
            s.work=Path(folder)
            cmd,env=cli_tool(arm,s.work,s.key)
            s.started=time.perf_counter()
            p=subprocess.run(cmd,cwd=s.work,env=env,input=s.prompt.encode(),capture_output=True,timeout=70 if test else 1600)
            elapsed=time.perf_counter()-s.started
            ok=len(s.hist)==s.budget and s.received==s.budget and not s.errors and p.returncode==0
            print(now(),arm,d.seed,len(s.hist),s.received,round(elapsed,2),p.returncode,s.errors[:2],flush=True)
            if not ok:
                if test:
                    for b in (p.stdout,p.stderr):
                        lines=b.decode('utf8','replace').replace(s.key,'KEY').splitlines()
                        print([l[:250] for l in lines if any(x in l.lower() for x in ('error','denied','permission'))][-2:],flush=True)
                else:
                    raise RuntimeError('Incomplete tool-use run')
            if ok and not test:
                dump(dest,dict(arm=arm,seed=d.seed,complete=True,history=s.hist,elapsed=elapsed,receipts=s.received,
                               nominee=min(s.hist,key=lambda x:x['bpb'])['index'],protocol=sha(NATIVE/'protocol.json')))
    finally:
        s.shutdown()
        s.server_close()


if __name__=='__main__':
    test='--live' not in sys.argv
    arms=[a for a in sys.argv[1:] if a in EXTERNAL] or EXTERNAL
    if not test:
        spec=dict(main=sha(SPEC),sources={x:sha(ROOT/x) for x in ('mcp_tool.py','sessions.py','native_loop.py')},
                  versions=versions(EXTERNAL),seeds=NATIVE_SEEDS,arms=EXTERNAL,budget=BUDGET,
                  scope='One CLI session. Only the query function is exposed to the model. Tool dispatch and feedback via actual CLI and stdio MCP. Terminal acknowledgment is a fixed transport event.')
        assert spec['versions']==load(SPEC)['versions']
        if not (NATIVE/'protocol.json').exists():
            dump(NATIVE/'protocol.json',spec)
        assert load(NATIVE/'protocol.json')==spec
    for seed in ([1977] if test else NATIVE_SEEDS):
        for arm in arms:
            run(arm,Domain(seed,plan['design']),test)
