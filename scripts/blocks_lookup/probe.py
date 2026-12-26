from bridge import *
srv=make_server()
for a in sys.argv[1:] or ['direct',*CLI]:
    try:
        ver=versions([a])[a] if a in CLI else None
        print('version',a,ver,flush=True)
        task=dict(prompt='This is a local transport check. Reply with OK only.',grammar='root ::= "OK"\n',seed=5120)
        result,wire=propose(srv,a,task,ver)
        print(a,result,wire['usage'],flush=True)
    except Exception as err:
        print(a,repr(err),srv.errors,srv.misc,flush=True)
srv.shutdown()
