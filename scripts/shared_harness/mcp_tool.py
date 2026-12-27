import json
import sys
from http.client import HTTPConnection


def serve(item):
    TOOL=dict(name='evaluate',description=f'Evaluate exactly one proposed {item}. Input the compact proposal string and receive measured development BPB.',
              inputSchema=dict(type='object',properties=dict(proposal=dict(type='string')),required=['proposal'],additionalProperties=False),
              annotations=dict(readOnlyHint=True,destructiveHint=False,openWorldHint=False))
    port=int(sys.argv[1])
    key=sys.argv[2]
    stream=sys.stdin.buffer
    while line:=stream.readline():
        if not line.strip():
            continue
        framed=line.lower().startswith(b'content-length:')
        if framed:
            size=int(line.strip().split(b':')[-1])
            while stream.readline().strip():
                pass
            line=stream.read(size)
        q=json.loads(line)
        if 'id' not in q:
            continue
        m=q['method']
        result={}
        error=None
        if m=='initialize':
            result=dict(protocolVersion=q['params']['protocolVersion'],capabilities=dict(tools={}),
                        serverInfo=dict(name='golf',version='1.0.0'))
        elif m=='tools/list':
            result={'tools':[TOOL]}
        elif m=='tools/call':
            assert q['params']['name']=='evaluate'
            conn=HTTPConnection('127.0.0.1',port,timeout=20)
            conn.request('POST','/score/'+key,json.dumps(q['params']['arguments']).encode(),{'Content-Type':'application/json'})
            resp=conn.getresponse()
            text=resp.read().decode()
            conn.close()
            result={'content':[{'type':'text','text':text}],'isError':resp.status!=200}
        elif m=='resources/list':
            result={'resources':[]}
        elif m=='resources/templates/list':
            result={'resourceTemplates':[]}
        elif m=='prompts/list':
            result={'prompts':[]}
        elif m!='ping':
            error=dict(code=-32601,message='Unknown method')
        value={'error':error} if error else {'result':result}
        body=json.dumps({'jsonrpc':'2.0','id':q['id'],**value}).encode()
        frame=(f'Content-Length: {len(body)}\r\n\r\n'.encode()+body) if framed else body+b'\n'
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()
