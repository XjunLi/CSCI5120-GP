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
BASE=ROOT.parents[1]
RUN=BASE/'runs'/'blocks-lookup'
DATA=RUN
TOOLS=RUN/'tools'
os.environ['PATH']=str(TOOLS/'node-v24.24.0-linux-x64/bin')+os.pathsep+os.environ.get('PATH',os.defpath)
SHARED = ROOT.parent / 'shared_harness'
WORKER = SHARED / 'harness_worker.py'
SESSION_PORT = 18881
TITLE = 'Blocks experiment'
TEST_RULE = 'KV'

nm=TOOLS/'node_modules'
CLI={'codex':nm/'.bin/codex','pi':nm/'.bin/pi','opencode':nm/'@opencode/cli-linux-x64/bin/opencode',
     'claude':nm/'@anthropic-ai/claude-code-linux-x64/claude','claw':TOOLS/'claw','dsh':TOOLS/'dsh/node_modules/.bin/dsh'}
MODEL = 'qwen3-4b-instruct-2507-q4km'
SERVER_PORT = 18764+2*int(os.environ.get('BLOCK_SLOT','0'))
FRONT_PORT = SERVER_PORT+1
SHA = '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'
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
