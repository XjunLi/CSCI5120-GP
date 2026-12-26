import itertools,csv,torch
from lab.trainer import build_model
from lab.protocol import TRACKS,baseline
from pathlib import Path
torch.set_num_threads(1)
axes=TRACKS['blocks']
base=baseline('team')
with Path(__file__).with_name('architectures.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow([*axes,'parameters','layers','ve_layers'])
 for vals in itertools.product(*axes.values()):
    cfg=base|dict(zip(axes,vals))
    m=build_model(cfg,'team',torch.device('cpu'))
    actual=''.join('L' if x[0]==1024 else 'S' for x in m.window_sizes)
    row=[*vals,sum(p.numel() for p in m.parameters()),actual,','.join(str(int(i)+1) for i in m.value_embeds.keys())]
    w.writerow(row)
    if sum(cfg[k]!=base[k] for k in axes)<=1: print(row)
