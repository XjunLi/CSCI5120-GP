import gzip
import io
import json
import os
import hashlib
import time
import zlib
import threading
import tempfile
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from runtime import *

sys.path.insert(0,str(WORKER.parent))
import harness_worker as hw

URL=f'http://127.0.0.1:{FRONT_PORT}/v1'
SAMPLING=dict(temperature=0.6, top_p=0.9, top_k=20, min_p=0, repeat_penalty=1.0, max_tokens=52)


def hashtext(t):
    return hashlib.sha256(t.encode()).hexdigest()


def textpart(content):
    if isinstance(content,str):
        return content
    return '\n'.join(x['text'] for x in content if x.get('type') in ('text','input_text','output_text'))


def normalize(data,cwd=None):
    msgs=[]
    system=data.get('instructions') or data.get('system')
    if system:
        msgs.append(dict(role='system',content=textpart(system)))
    for message in data.get('messages') or data['input']:
        r=message.get('role')
        if r is None and message.get('type')!='message':
            raise ValueError('unexpected input type: '+str(message.get('type')))
        if r=='developer':
            r='system'
        assert r in ('user','system','assistant'), r
        text=textpart(message['content'])
        if text:
            msgs.append(dict(role=r,content=text))
    if cwd:
        for m in msgs:
            for form in (str(cwd),cwd.as_posix(),str(cwd).replace(chr(92),chr(92)*2)):
                m['content']=m['content'].replace(form,'WORKSPACE')
    return msgs


def generate(msgs, task, log):
    prompt=task['prompt']
    assert any(prompt.replace('\r','') in m['content'].replace('\r','') for m in msgs if m['role']=='user'), 'prompt mismatch'
    log.update(role_lengths=[(m['role'],len(m['content'])) for m in msgs],
               request_digest=hashtext(json.dumps(msgs)),input_digest=hashtext(prompt),
               grammar_digest=hashtext(task['grammar']),model=MODEL,seed=task['seed'])
    d=dict(model=MODEL, messages=msgs, seed=task['seed'], grammar=task['grammar'],
           stream=False,cache_prompt=True,**SAMPLING)
    out=http('/v1/chat/completions',d)
    ch=out['choices'][0]
    assert ch['finish_reason']=='stop' and out['model']==MODEL
    txt=ch['message']['content']
    log.update(answer=txt,usage=out['usage'],timings=out.get('timings',{}))
    return out


def anthropic(raw):
    text=raw['choices'][0]['message']['content']
    usage=raw['usage']
    msg=dict(id=raw['id'],type='message',role='assistant',model=MODEL,content=[],
             stop_reason=None,stop_sequence=None,usage=dict(input_tokens=usage['prompt_tokens'],output_tokens=0))
    new=dict(type='text',text=text)
    frames=[dict(type='message_start',message=msg),
            dict(type='content_block_start',index=0,content_block=dict(type='text',text='')),
            dict(type='content_block_delta',index=0,delta=dict(type='text_delta',text=text)),
            dict(type='content_block_stop',index=0),
            dict(type='message_delta',delta=dict(stop_reason='end_turn',stop_sequence=None),
                 usage=dict(output_tokens=usage['completion_tokens'])),dict(type='message_stop')]
    return msg | dict(content=[new],stop_reason='end_turn',
                      usage=msg['usage']|dict(output_tokens=usage['completion_tokens'])),frames


def responses(raw):
    text=raw['choices'][0]['message']['content']
    u=raw['usage']
    tok=dict(input_tokens=u['prompt_tokens'],output_tokens=u['completion_tokens'],total_tokens=u['total_tokens'],
             input_tokens_details=u.get('prompt_tokens_details',{}),output_tokens_details={'reasoning_tokens':0})
    msg=dict(type='message',id='msg_'+raw['id'],role='assistant',content=[],status='in_progress')
    segment=dict(type='output_text',annotations=[],logprobs=[],text=text)
    done=msg|dict(status='completed',content=[segment])
    start=dict(id='resp_'+raw['id'],object='response',created_at=raw['created'],model=MODEL,
               status='in_progress',error=None,output=[],usage=None)
    end=start|dict(status='completed',output=[done],usage=tok)
    loc=dict(output_index=0,content_index=0,item_id=msg['id'])
    frames=[dict(type='response.created',response=start),
            dict(type='response.in_progress',response=start),
            dict(type='response.output_item.added',output_index=0,item=msg),
            dict(type='response.content_part.added',**loc,part=segment|dict(text='')),
            dict(type='response.output_text.delta',**loc,delta=text,logprobs=[]),
            dict(type='response.output_text.done',**loc,text=text,logprobs=[]),
            dict(type='response.content_part.done',**loc,part=segment),
            dict(type='response.output_item.done',output_index=0,item=done),
            dict(type='response.completed',response=end)]
    return end,[v|dict(sequence_number=i) for i,v in enumerate(frames)]


def chat(raw):
    body={k:raw[k] for k in ('id','created','model')}
    body['object']='chat.completion.chunk'
    def chunk(delta,finish=None):
        return body|dict(choices=[dict(index=0,delta=delta,finish_reason=finish)])
    return raw,[chunk(raw['choices'][0]['message']),chunk({},'stop')|dict(usage=raw['usage'])]


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send_data(self, data, mime='application/json', status=200):
        buf=data.encode('utf8') if isinstance(data,str) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(buf)))
        self.send_header('Connection','close')
        self.end_headers()
        self.wfile.write(buf)

    def do_GET(self):
        if self.path in ('/models','/v1/models'):
            self.send_data(http('/v1/models'))
        elif self.path=='/health':
            self.send_data({'status':'ok'})
        else:
            self.send_data({},status=404)

    def parse_body(self):
        buf=b''
        if self.headers.get('Transfer-Encoding','').lower()=='chunked':
            while True:
                n=int(self.rfile.readline(8192).split(b';',1)[0].strip(),16)
                if n==0:
                    break
                buf+=self.rfile.read(n)
                assert self.rfile.read(2)==b'\r\n' and len(buf)<2_000_000
        else:
            n=int(self.headers.get('Content-Length','0'))
            assert 0<n<2_000_000
            buf=self.rfile.read(n)
        encoding=self.headers.get('Content-Encoding','identity').lower()
        if encoding=='gzip':
            buf=gzip.decompress(buf)
        elif encoding=='deflate':
            buf=zlib.decompress(buf)
        elif encoding=='zstd':
            import zstandard
            buf=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(buf)).read(2_000_000)
        return json.loads(buf)

    def do_POST(self):
        path=self.path.split('?')[0]
        srv=self.server
        try:
            data=self.parse_body()
            if path=='/v1/messages/count_tokens':
                n=len(http('/tokenize',dict(content=json.dumps(normalize(data))))['tokens'])
                return self.send_data(dict(input_tokens=n))
            convert={'/v1/chat/completions':chat,'/v1/messages':anthropic,'/v1/responses':responses}[path]
            assert srv.task is not None
            log=dict(path=path,declared_tools=len(data.get('tools') or []),sent_tools=0,
                     client_model=data.get('model'),stream=bool(data.get('stream')))
            msgs=normalize(data,srv.work)
            if not any(srv.task['prompt'].replace('\r','') in m['content'].replace('\r','') for m in msgs):
                srv.misc.append((path,[len(m['content']) for m in msgs]))
                return self.send_data({'error':{'message':'Only benchmark proposals allowed'}},status=400)
            with srv.lock:
                if srv.wire:
                    raise RuntimeError('multiple generation attempts')
                srv.wire.append(log)
                raw=generate(msgs,srv.task,log)
                response,frames=convert(raw)
            if not data.get('stream'):
                return self.send_data(response)
            parts=[]
            for f in frames:
                event='event: '+f['type']+'\n' if 'type' in f else ''
                parts.append(event+'data: '+json.dumps(f)+'\n\n')
            if convert is chat:
                parts.append('data: [DONE]\n\n')
            self.send_data(''.join(parts),'text/event-stream')
        except Exception as err:
            srv.errors.append(repr(err)[:170])
            self.send_data({'error':{'message':'Local request failed'}},status=400)


def make_server():
    server=ThreadingHTTPServer(('127.0.0.1',FRONT_PORT),Handler)
    server.lock=threading.Lock()
    server.task=None
    server.work=None
    server.misc=[]
    server.errors=[]
    server.wire=[]
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server


def native_env(arm,cwd):
    env=hw.local_environment(cwd,URL)
    env.update(NO_PROXY='127.0.0.1,localhost',HTTP_PROXY='http://127.0.0.1:1',HTTPS_PROXY='http://127.0.0.1:1',
               NO_COLOR='1',DO_NOT_TRACK='1',OPENCODE_DISABLE_AUTOUPDATE='1',OPENCODE_DISABLE_MODELS_FETCH='1')
    exe=str(CLI[arm])
    alias=('pg-local/' if arm in ('pi','opencode','dsh') else 'local/' if arm=='claw' else '')+MODEL
    cmd=hw.invocation(arm,exe,alias,cwd,env,URL)
    if arm=='opencode':
        cmd+=['--title','Optimizer experiment']
    return cmd,env,alias


def versions(arms):
    found={}
    with tempfile.TemporaryDirectory() as folder:
        for arm in arms:
            d=Path(folder)/arm
            d.mkdir()
            cmd,env,_=native_env(arm,d)
            p=subprocess.run([cmd[0],'--version'],cwd=d,env=env,capture_output=True,timeout=30)
            found[arm]=hw.cli_version((p.stdout+p.stderr).decode('utf8','replace'))
    return found


def propose(srv,arm,task,version=None):
    srv.task=task
    srv.wire=[]
    srv.errors=[]
    srv.misc=[]
    started=time.perf_counter()
    try:
        if arm in CLI:
            with tempfile.TemporaryDirectory(prefix='opt-choice-',ignore_cleanup_errors=True) as folder:
                work=Path(folder)
                srv.work=work
                cmd,env,alias=native_env(arm,work)
                stdout=hw.run_process(cmd,task['prompt'],work,env,200)
                text,usage,model=hw.final_fields(arm,stdout,work,version,alias)
                if model is not None:
                    assert MODEL in model, model
                assert not srv.errors, srv.errors
                assert len(srv.wire)==1 and text.strip()==srv.wire[0]['answer'].strip(), 'CLI output mismatch'
                srv.wire[0].update(native_version=version,native_usage=usage,other_requests=srv.misc)
        else:
            log=dict(path='direct',sent_tools=0)
            srv.wire.append(log)
            raw=generate([dict(role='system',content='You are a machine learning researcher.'),
                          dict(role='user',content=task['prompt'])],task,log)
            text=raw['choices'][0]['message']['content']
        return text.strip(),srv.wire[0] | dict(seconds=time.perf_counter()-started)
    finally:
        srv.task=None
        srv.work=None


if __name__=='__main__':
    smoke=RUN/'smoke'
    smoke.mkdir(exist_ok=True,parents=True)
    srv=make_server()
    arms=sys.argv[1:] or ['direct',*CLI]
    vs=versions([a for a in arms if a in CLI])
    print(vs,flush=True)
    for arm in arms:
        task=dict(prompt='Select one experimental code from A 1 X or B 2 Y. Output one code only.',grammar='root ::= "A 1 X" | "B 2 Y"',seed=3311)
        try:
            text,log=propose(srv,arm,task,vs.get(arm))
            print(arm,text,log['usage'],round(log['seconds'],2),flush=True)
            dump(smoke/(arm+'.json'),log)
        except Exception as e:
            print(arm,repr(e)[:240],srv.errors,srv.misc,[(r.get('path'),r.get('answer')) for r in srv.wire],flush=True)
    srv.shutdown()
