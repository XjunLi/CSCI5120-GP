import json,sys,os,time,tempfile,subprocess,secrets,threading
from pathlib import Path
from runtime import ROOT,MODEL,CLI,http,dump,sha
from bridge import Handler,ThreadingHTTPServer,native_env,URL,hashtext,generate,versions
from search import Domain,blank,EXTERNAL,BUDGET

from runtime import SESSION_PORT as PORT
ADDR=f'http://127.0.0.1:{PORT}/v1'


def cli_tool(arm,d,key):
    cmd,env,alias=native_env(arm,d)
    cmd=[s.replace(URL,ADDR) for s in cmd]
    for k in ('ANTHROPIC_BASE_URL','OPENAI_BASE_URL'):
        if k in env:
            env[k]=env[k].replace(URL.removesuffix('/v1'),ADDR.removesuffix('/v1'))
    tool=dict(command=sys.executable,args=['-B','-u',str(ROOT/'mcp_tool.py'),str(PORT),key])
    mcp=dict(mcpServers={'golf':tool})
    def read(p):
        return json.loads(p.read_text(encoding='utf8').replace(URL,ADDR))
    if arm=='pi':
        env['NODE_DISABLE_COMPILE_CACHE']='1'
        tool['exposure']='direct'
        home=Path(env['PI_CODING_AGENT_DIR'])
        dump(home/'models.json',read(home/'models.json'))
        dump(home/'mcp.json',mcp)
        cmd.remove('--no-mcp')
        cmd.remove('--no-tools')
        cmd.remove('--no-extensions')
        cmd+=['--tools','mcp__golf__*']
    elif arm=='claude':
        dump(d/'tool.json',mcp)
        cmd.remove('--safe-mode')
        cmd.remove('--restricted')
        cmd.remove('--disallowedTools')
        cmd.remove('mcp__*')
        cmd+=['--mcp-config',str(d/'tool.json'),'--strict-mcp-config','--allowedTools','mcp__golf__evaluate','--max-turns','25']
    elif arm=='codex':
        prefix='mcp_servers.golf.'
        cfg={'command':tool['command'],'args':tool['args'],'required':True,'startup_timeout_sec':15}
        for k,v in cfg.items():
            cmd[-1:-1]=['-c',prefix+k+'='+json.dumps(v)]
    elif arm=='opencode':
        p=d/'opencode.json'
        doc=read(p)
        doc['mcp']={'servers':{'golf':{'type':'local','command':[tool['command'],*tool['args']]}}}
        doc['permissions']=[dict(action='*',resource='*',effect='deny'),dict(action='golf*',resource='*',effect='allow'),dict(action='mcp*',resource='*',effect='allow')]
        dump(p,doc)
    elif arm=='claw':
        dump(d/'.claw/settings.json',mcp)
        cmd[cmd.index('web_fetch')]='mcp__golf__evaluate'
    elif arm=='dsh':
        p=d/'proposal.yml'
        doc=[x for x in read(p) if x['id']!='mcp-resources']
        doc.append(dict(insert=[dict(id='mcp-golf',name='@deepseek-ai/dsh-mcp-client',
                        config=dict(serverName='golf',transport='stdio',**tool))]))
        dump(p,doc)
    return cmd,env


def toolnames(body):
    return [t.get('function',t).get('name','') for t in body.get('tools',[])]


class Discover(Handler):
    def do_POST(self):
        try:
            b=self.parse_body()
            for tool in b.get('tools',[]):
                if 'golf' in str(tool) and tool.get('type')=='namespace':
                    print('namespace',tool['name'],[(q.get('name'),list(q.keys())) for q in tool['tools']])
            if self.path.startswith('/v1/messages/count_tokens'):
                return self.send_data({'input_tokens':128})
            self.server.calls.append((self.path,toolnames(b),[m.get('role') for m in b.get('input',b.get('messages',[]))]))
            return self.send_data({'error':{'message':'end of capability probe'}},status=400)
        except Exception as ex:
            print(type(ex),str(ex)[:100])
            self.send_data({},status=400)


def open_server(handler):
    s=ThreadingHTTPServer(('127.0.0.1',PORT),handler)
    s.calls=[]
    s.key=secrets.token_hex(24)
    threading.Thread(target=s.serve_forever,daemon=True).start()
    return s


def inspect(arms):
    s=open_server(Discover)
    for arm in arms:
        s.calls=[]
        with tempfile.TemporaryDirectory(prefix='opt-mcp-',ignore_cleanup_errors=True) as folder:
            d=Path(folder)
            cmd,env=cli_tool(arm,d,s.key)
            try:
                res=subprocess.run(cmd,cwd=d,env=env,input=b'Use the golf evaluate tool.',capture_output=True,timeout=32)
                print(arm,res.returncode,s.calls,flush=True)
                if not s.calls:
                    print((res.stdout+res.stderr).decode('utf8','replace').replace(s.key,'KEY')[-480:],flush=True)
            except subprocess.TimeoutExpired:
                print(arm,'probe timed out',s.calls,flush=True)
    s.shutdown()
    s.server_close()


if __name__=='__main__':
    inspect(sys.argv[1:] or EXTERNAL)
