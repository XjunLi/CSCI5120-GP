from architecture import *
from lab.protocol import identity
from research import measured,experiment
import tempfile
from pathlib import Path
torch.set_num_threads(1)
assert len(set(map(identity,design())))==1080
spec,data=experiment('smoke','blocks',42,'validation','validation')
with tempfile.TemporaryDirectory() as t:
 for i,c in enumerate(design('smoke')):
    if c['window_pattern']!='SSSL' or c['kv_heads']!=2:continue
    r=measured(c,spec,data,Path(t)/'tmp.ptz')
    assert r['status']=='ok'
    print('ok',i,flush=True)
 print('all 90 passed')
