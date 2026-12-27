import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request


def codex_exe():
    exe = shutil.which(os.environ.get("CODEX_CLI", ""))
    if not exe:
        raise RuntimeError("Set CODEX_CLI to the installed Codex executable.")
    return str(Path(exe).resolve())


def call_codex(prompt,spec):
    schema=dict(type='object',additionalProperties=False,required=list(spec),properties={
        k:dict(type='string',**({'enum':v} if v else {})) for k,v in spec.items()})
    exe=codex_exe()
    with tempfile.TemporaryDirectory(prefix='research-query-') as d:
        schemafile=Path(d)/'shape.json'
        schemafile.write_text(json.dumps(schema),encoding='ascii')
        cmd=[exe,'exec','--model','gpt-6.3-astra','-c','model_reasoning_effort="medium"',
            '--ephemeral','--skip-git-repo-check','--ignore-user-config','--sandbox','read-only',
            '--disable','apps','--disable','plugins','--disable','shell_tool','--disable','unified_exec',
            '--disable','multi_agent_v2','--disable','memories','-c','web_search="disabled"',
            '--json','--output-schema',str(schemafile),'-']
        env={k:v for k,v in os.environ.items() if k.upper()!='DEEPSEEK_API_KEY'}
        r=subprocess.run(cmd,env=env,cwd=d,input=prompt.encode(),capture_output=True,timeout=210,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    events=[]
    for line in r.stdout.decode('utf8','replace').splitlines():
        if not line.startswith('{'):continue
        events.append(json.loads(line))
    types=[e.get('item',{}).get('type') for e in events if e.get('type')=='item.completed']
    if any(t not in ('agent_message','reasoning') for t in types):
        raise RuntimeError('Unexpected tool use. Excluding this call. '+str(types))
    messages=[e['item']['text'] for e in events if e.get('type')=='item.completed' and e['item'].get('type')=='agent_message']
    usage=[e.get('usage',{}) for e in events if e.get('type')=='turn.completed']
    if r.returncode or len(messages)!=1 or not usage:
        raise RuntimeError("Codex returned no usable structured answer. Check the installed CLI and model access.")
    return messages[0],usage[-1]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def call_deepseek(system,prompt,spec,out,tokens):
    description={k:v if v else 'short string' for k,v in spec.items()}
    extra='\nReturn just one JSON object. Required fields and permitted string values: '+json.dumps(description)+'. Use strings for ALL fields, including width and choice. No markdown. Be concise.'
    body=json.dumps(dict(model='deepseek-flash',messages=[dict(role='system',content=system),dict(role='user',content=prompt+extra)],
                         temperature=.6,thinking=dict(type='disabled'),response_format=dict(type='json_object'),
                         max_tokens=tokens,stream=False),ensure_ascii=False).encode()
    credential=os.environ.get('DEEPSEEK_API_KEY','').strip()
    if not credential:
        raise RuntimeError('Set DEEPSEEK_API_KEY explicitly before a live DeepSeek run.')
    ledger=out/'spend.json'
    entries=json.loads(ledger.read_bytes()) if ledger.exists() else []
    reserved=sum(e['upper_microcny'] for e in entries)
    bound=2*(len(body)+2048)+8*tokens
    if reserved+bound>2_000_000:
        raise RuntimeError('Historical pilot budget exhausted before the next call.')
    item=dict(upper_microcny=bound,status='reserved')
    entries.append(item)
    ledger.write_text(json.dumps(entries,indent=2),encoding='utf8')
    req=urllib.request.Request('https://api.deepseek.com/chat/completions',data=body,
                               headers={'Content-Type':'application/json'})
    req.add_unredirected_header('Authorization','Bearer '+credential)
    try:
        with urllib.request.build_opener(NoRedirect).open(req,timeout=95) as response:
            obj=json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'DeepSeek returned HTTP {exc.code}') from None
    if obj.get('model') not in ('deepseek-flash','deepseek-v4.1-flash-1214'):
        raise RuntimeError('Unexpected DeepSeek model. Check model availability.')
    u=obj['usage']
    inp=int(u['prompt_tokens'])
    generated=int(u['completion_tokens'])
    if min(inp,generated)<0:
        raise ValueError('Invalid token counts')
    upper=2*inp+8*generated
    item.update(status='success',model=obj['model'],input_tokens=inp,output_tokens=generated,upper_microcny=upper)
    ledger.write_text(json.dumps(entries,indent=2),encoding='utf8')
    if upper>bound:
        raise RuntimeError('Historical token estimate exceeded. Check the provider ledger.')
    return obj['choices'][0]['message']['content'],u
