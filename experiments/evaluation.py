"""Lock validation winners and score their actual checkpoints on separate text."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from lab.protocol import ROOT, read, digest, write, identity
from .grid import checkpoint


def summarize(base, table, spec):
    locked, scores = [], defaultdict(list)
    for seed in spec['seeds']:
        for arm in spec['arms']:
            path = base/'traces'/spec['study']/str(seed)/(arm+'.json')
            result = read(path)
            rows = result['rows']
            if (result['arm']!=arm or result['seed']!=seed or not result['complete']
                or len(rows)!=spec['budget'] or len({v['index'] for v in rows})!=len(rows)):
                raise ValueError(f'Incomplete or invalid trajectory {path}')
            for r in rows:
                k=r['index']
                if not 0<=k<len(table['rows']) or table['rows'][k]['y']!=r['bpb']:
                    raise ValueError(f'Table mismatch {path}')
            best = min(rows,key=lambda v:v['bpb'])
            i = best['index']
            locked.append(dict(seed=seed,arm=arm,index=i,validation=best['bpb'],
                               design=table['rows'][i]['x'],trial=rows.index(best)+1))
            scores[arm].append(best['bpb'])
    write(base/'winners.json',dict(experiment=identity(spec), selections=locked))
    summary = {a:dict(runs=len(v), validation=mean(v)) for a,v in scores.items()}
    for a,v in scores.items():
        print(a, 'mean validation BPB', f'{mean(v):.6f}')
    other = 'rsi' if spec['protocol']=='program' else 'evolve'
    if 'fixed' in scores and other in scores:
        gains = [u-v for u,v in zip(scores['fixed'],scores[other],strict=True)]
        summary['paired'] = dict(gain=mean(gains),wins=sum(v>0 for v in gains),
                                 ties=gains.count(0),losses=sum(v<0 for v in gains))
        print('fixed minus',other,summary['paired'])
    write(base/'summary.json',summary)
    print('Saved',base/'summary.json')


def prepare_splits(profile, source, shard, temp):
    if profile=='smoke':
        return source, ['confirm']
    if not shard or not shard.is_file():
        raise ValueError('Pass --shard /path/to/shard_06542.parquet for team evaluation.')
    from lab.corpus import documents, prefix
    manifest = read(ROOT/'results/optimizer_harness/holdout.json')['files']
    stream = documents(shard)
    splits = [f'new{i}' for i in range(1,9)]
    for name in ['dev','confirm',*splits]:
        block = '\n'.join(prefix(stream,131072)).encode('utf8')
        if digest(block)!=manifest[name+'.txt']['sha256']:
            raise ValueError(f'Unexpected text in {name}')
        (temp/(name+'.txt')).write_bytes(block)
    return temp,splits


def rescore(root, protocol, shard):
    from lab.corpus import corpus
    from lab.trainer import evaluate, training_device
    base = root/protocol
    spec = read(base/'search.json')
    if spec['source']!='trained':
        raise ValueError('Fresh evaluation requires checkpoints from train, not a published score table.')
    path = root/'tables'/(spec['study']+'.json')
    if digest(path.read_bytes())!=spec['table_sha256']:
        raise ValueError('Training table changed since search.')
    table = read(path)
    profile = table['provenance']['profile']
    data,manifest = corpus(profile)
    if identity(manifest)!=read(root/'training.json')['corpus']:
        raise ValueError('Corpus changed since training.')
    device = training_device(profile)
    nominations = read(base/'winners.json')
    if nominations['experiment']!=identity(spec):
        raise ValueError('Nomination set belongs to another experiment.')
    scores, selected, means = {}, [], defaultdict(list)
    with TemporaryDirectory(dir=root) as folder:
        texts,splits=prepare_splits(profile,data,shard,Path(folder))
        weights=[(texts/(name+'.txt')).stat().st_size for name in splits]
        for nomination in nominations['selections']:
            idx = nomination['index']
            if idx not in scores:
                values = []
                for model in table['rows'][idx]['models']:
                    ptz = checkpoint(root,model)
                    val = evaluate(ptz,model['sha256'],data,'dev',device)
                    if not math.isclose(val,model['bpb'],abs_tol=1e-5):
                        raise ValueError(f'Validation mismatch: {ptz}')
                    blocks=[evaluate(ptz,model['sha256'],texts,name,device) for name in splits]
                    values.append(sum(w*b for w,b in zip(weights,blocks))/sum(weights))
                scores[idx]=mean(values)
            means[nomination['arm']].append(scores[idx])
            selected.append(dict(**nomination,held_out=scores[idx]))
    out=base/'held_out.csv'
    with out.open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=selected[0])
        wr.writeheader()
        wr.writerows(selected)
    for name,values in means.items():
        print(name,'mean held-out BPB',f'{mean(values):.6f}')
    print('Saved',out)
