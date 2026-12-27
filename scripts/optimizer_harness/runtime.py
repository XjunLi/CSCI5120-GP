import argparse
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
DATA = BASE / 'results' / 'optimizer_harness'
RUN = BASE / 'runs' / 'optimizer_harness'
TOOLS = Path(os.environ.get('HARNESS_TOOLS', BASE.parent / 'harness-tools'))
RUNTIME = TOOLS / 'local-inference'
SERVER = RUNTIME / 'runtime' / 'llama-server.exe'
MODEL = 'qwen3-4b-instruct-2507-q4km'
SERVER_PORT = 18764
FRONT_PORT = 18765
GGUF = RUNTIME / 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
SHA = '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'
REV = 'a06e946bb6b655725eafa393f4a9745d460374c9'
CLI = {
    'codex':Path(shutil.which('codex.exe') or 'codex.exe'),
    'pi':TOOLS/'node_modules/.bin/pi.cmd',
    'opencode':TOOLS/'node_modules/@opencode/cli/bin/opencode.exe',
    'claude':TOOLS/'node_modules/@anthropic-ai/claude-code/bin/claude.exe',
    'claw':TOOLS/'claw/claw.exe',
    'dsh':Path.home()/'AppData/Local/Programs/DeepSeek Harness/resources/runtime/cli/bin/dsh.cmd'
}
SHARED = ROOT.parent / 'shared_harness'
WORKER = SHARED / 'harness_worker.py'
SESSION_PORT = 18766
TITLE = 'Optimizer experiment'
TEST_RULE = 'RATE'



def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(path)


def http(endpoint, data=None, port=SERVER_PORT, timeout=240):
    c=HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        c.request('POST' if data is not None else 'GET',endpoint,
                  json.dumps(data).encode() if data is not None else None,{'Content-Type':'application/json'})
        r=c.getresponse()
        body=r.read()
        if r.status!=200:
            raise RuntimeError((r.status,body[:200]))
        return json.loads(body)
    finally:
        c.close()


def start(tiny=False,threads=8):
    model=RUNTIME/'qwen2.5-0.5b-instruct-q8_0.gguf' if tiny else GGUF
    digest=sha(model)
    if digest != ('ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e' if tiny else SHA):
        raise ValueError('model mismatch')
    name='local-smoke' if tiny else MODEL
    args=[str(SERVER),'--host','127.0.0.1','--port',str(SERVER_PORT),'--model',str(model),'--alias',name,
          '--parallel','1','--ctx-size','24576','--threads',str(threads),'--threads-batch','16',
          '--n-gpu-layers','0','--offline','--no-webui','--no-warmup','--cache-ram','1536',
          '--seed','5120','--temp','0.6','--top-k','20','--top-p','0.9','--n-predict','64']
    log=RUN/('smoke' if tiny else 'logs')
    log.mkdir(exist_ok=True,parents=True)
    with (log/'llama.log').open('ab') as f:
        p=subprocess.Popen(args,stdout=f,stderr=f,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            for _ in range(180):
                if p.poll() is not None:
                    raise RuntimeError('server exited '+str(p.returncode))
                try:
                    assert http('/v1/models')['data'][0]['id']==name
                    break
                except (OSError,RuntimeError):
                    time.sleep(.5)
            else:
                raise TimeoutError('server not ready')
            dump(log/'server.json',dict(process=p.pid,model=name,sha256=digest,bytes=model.stat().st_size,
                 revision=REV if not tiny else None,server_sha=sha(SERVER),args=args[1:]))
            print('ready',p.pid,name,flush=True)
            while p.poll() is None:
                if (log/f'stop-{p.pid}').exists():
                    break
                time.sleep(2)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=20)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    start(a.smoke)
