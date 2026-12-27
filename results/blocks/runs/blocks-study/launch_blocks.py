from pathlib import Path
from subprocess import Popen,check_output
import sys,time,os,json,urllib.request
from filelock import FileLock
out=Path('runs/blocks-study')
tools=Path.home()/'optimizer-pilot'
model='Qwen3-8B-Q4_K_M-d98cdcbd'
def idle(i):
    def query(q):
        return check_output(['nvidia-smi','-i',str(i),'--query-'+q,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    return not query('compute-apps=pid') and int(query('gpu=utilization.gpu'))<10
def log(*args): print(time.ctime(),*args,flush=True)
def done(s):
    root=Path(f'runs/blocks-{s}')
    return all(len(list((root/a).glob('trial-*.json')))==6 for a in ['fixed','adaptive'])
with FileLock(str(out/'queue.lock'),timeout=0):
    pending=[s for s in [42,43,44] if not done(s)]
    active={}
    server=None
    port=18521
    prev=set()
    try:
        while pending or active:
            for i,(s,p) in list(active.items()):
                if p.poll() is not None:
                    log('exit',s,p.returncode)
                    del active[i]
                    if p.returncode or not done(s): log('check',s)
            free={i for i in [0,1] if i not in active and idle(i)} if pending else set()
            for i in sorted(free & prev):
                if not pending: break
                if server is None:
                    server=Popen([tools/'llama-b12359/llama-server','-m',tools/'qwen.gguf','--alias',model,'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','12','-c','16384','--parallel','1','--temp','0','--seed','42','--offline','--no-webui','--reasoning','off'],stdout=open(out/'server.log','a'),stderr=-2,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
                    for _ in range(60):
                        if server.poll() is not None: raise RuntimeError('server exited')
                        try:
                            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as r:
                                if r.status==200:break
                        except OSError: time.sleep(2)
                    else: raise TimeoutError()
                if not idle(i):continue
                s=pending.pop(0)
                log('starting seed',s,'GPU',i)
                active[i]=(s,Popen([sys.executable,'-u','run_pair.py',f'runs/blocks-{s}','--track','blocks','--profile','team','--seed',str(s),'--agent','llama.cpp-b12359','--model',model,'--port',str(port)],stdout=open(out/f'seed-{s}.log','a'),stderr=-2,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')))
            prev=free
            if pending or active:
                log('pending',pending,'active',list(active))
                time.sleep(30)
    finally:
        if server is not None and server.poll() is None:server.terminate();server.wait()
    assert all(done(s) for s in (42,43,44))
    log('complete')
