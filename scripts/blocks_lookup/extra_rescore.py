from verify import *
from lab.trainer import training_device,evaluate
from lab.corpus import documents,prefix
import tempfile
lock=read(RUN/'extra/locked.json')
assert lock['protocol']==sha(specpath)
files=read(RUN/'holdout.json')['files']
source=Path.home()/'.cache/autoresearch/data/shard_06542.parquet'
assert sha(source)==files[source.name]['sha256']
dev=training_device('team')
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)
    stream=documents(source)
    names=['new'+str(i) for i in range(1,9)]
    for b in ['dev','confirm']+names:
        data='\n'.join(prefix(stream,131072)).encode()
        if b=='confirm':continue
        file=path/(b+'.txt')
        file.write_bytes(data)
        assert sha(file)==files[file.name]['sha256']
    sizes=[files[b+'.txt']['bytes'] for b in names]
    rows=[]
    for i,digest in lock['models'].items():
        r,artifact=table(42,int(i))
        assert r['model_sha256']==digest
        score=evaluate(artifact,digest,path,'dev',dev)
        assert abs(score-r['val_bpb'])<0.00001,(score,r['val_bpb'])
        vals=[evaluate(artifact,digest,path,b,dev) for b in names]
        fresh=sum(x*y for x,y in zip(vals,sizes))/sum(sizes)
        rows.append([i,score,*vals,fresh])
        print(i,score,fresh,flush=True)
    save('extra/holdout_scores','index dev '+' '.join(names)+' fresh',rows)
