from lab.protocol import baseline,TRACKS
from research import experiment,measured
import tempfile,itertools
from pathlib import Path
spec,data=experiment('smoke','blocks',42,'check','check')
axes=TRACKS['blocks']
with tempfile.TemporaryDirectory() as tmp:
 for i,vals in enumerate(itertools.product(*axes.values()),1):
    c=baseline('smoke')|dict(zip(axes,vals))
    r=measured(c,spec,data,Path(tmp)/'check.ptz')
    assert r['status']=='ok' and r['steps']==8 and r['tokens']==2048
    print(i,vals,'ok')
