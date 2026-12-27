"""Train a grid and expose one validation score per candidate to the search protocols."""
from itertools import product
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from lab.protocol import (ROOT, BYTE_LIMIT, PROFILES, allowed, digest, identity,
                          read, source_hashes, training_config, write)


def points(spec, profile):
    track = spec['training']
    if track == 'optimizer_grid':
        from lab.lookup_space import plan, TARGET
        for r in plan(profile)[:TARGET]:
            c = r['config']
            yield [c['optimizer'], str(c['matrix_lr_scale']), r['recipe']], c
    elif track == 'depth_plus':
        for ties in product([False, True], repeat=3):
            for layout in (['pairs','stack'] if all(ties) else ['stack']):
                edit = dict(zip(('share_attention','share_mlp','share_values'), ties), layout=layout)
                if not any(ties):
                    edit = dict(unique_layers=8, repeats=1)
                x = ['shared' if tie else 'separate' for tie in ties] + [layout]
                yield x, training_config(track, profile, edit)
    else:
        axes = allowed(track, profile)
        for values in product(*(axes[k] for k in spec['axes'])):
            yield list(map(str, values)), training_config(track, profile, dict(zip(spec['axes'], values)))


def checkpoint(root, item):
    path = root / item['path']
    if not path.resolve().is_relative_to(root.resolve()) or digest(path.read_bytes()) != item['sha256']:
        raise ValueError(f'Checkpoint mismatch: {path}')
    return path


def train_grid(domain, spec, profile, root, limit=None):
    from lab.corpus import corpus
    from lab.trainer import train
    from filelock import FileLock
    data, manifest = corpus(profile)
    grid = list(points(spec, profile))
    seeds = spec['seeds']
    if domain in ('text','depth'):
        grid.sort(key=lambda x: x[0])
    size = len(grid)
    run = dict(domain=domain, profile=profile, spec=spec, sources=source_hashes(),
               corpus=identity(manifest), design=identity(grid))
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root/'grid.lock',timeout=1):
        metadata = root/'training.json'
        if metadata.exists():
            if read(metadata) != run:
                raise ValueError('Code, training data or design changed. Use a new run directory.')
        else:
            if any(f.name!='grid.lock' for f in root.iterdir()):
                raise ValueError('Choose a new output directory.')
            write(metadata,run)
        if domain=='optimizer':
            from lookup import worker, export_table
            raw = root/'optimizer'
            worker(SimpleNamespace(profile=profile, folder=raw, eager=profile=='smoke',
                                   limit=limit, seconds=864000, stop=size))
            count = export_table(raw,check_models=True)['completed']
            if count < size:
                print(f'{count}/{size} trained. Resume with the same command.')
                return
        rows, trained = [], 0
        for i,(x,cfg) in enumerate(grid):
            observations = []
            for seed in seeds:
                if domain=='optimizer':
                    p = raw/'rows'/f'{i:04d}.json'
                    m = read(p)
                    path = raw/'artifacts'/f'{i:04d}.ptz'
                    if m['index']!=i or m['config']!=cfg or m['status']!='ok':
                        raise ValueError(f'Missing or failed primary design at {i}. Inspect {p}.')
                else:
                    stem = root/'models'/str(seed)/f'{i:04d}'
                    p = stem.with_suffix('.json')
                    path = stem.with_suffix('.ptz')
                    if not p.exists():
                        if limit and trained>=limit:
                            print(f'Trained {trained} new models. Re-run to resume this grid.')
                            return
                        stem.parent.mkdir(parents=True,exist_ok=True)
                        tmp = path.with_suffix('.part')
                        m = train(cfg,profile,data,seed,tmp)
                        if m['status']!='ok':
                            raise ValueError(f'Ineligible model {i} at seed {seed}: {m}')
                        tmp.replace(path)
                        m.update(config=cfg,seed=seed,index=i)
                        write(p,m)
                        trained += 1
                        print(f'{domain} {i+1}/{size} seed={seed} BPB={m["val_bpb"]:.6f}',flush=True)
                    m = read(p)
                budget = PROFILES[profile]
                if (m['config']!=cfg or m['seed']!=seed or m['index']!=i or m['status']!='ok'
                    or m['steps']!=budget['steps'] or m['tokens']!=budget['steps']*budget['batch_tokens']
                    or m['artifact_bytes']>BYTE_LIMIT or not 0 < m['val_bpb'] < math.inf):
                    raise ValueError(f'Invalid training record {p}')
                item = dict(seed=seed,path=path.relative_to(root).as_posix(),sha256=m['model_sha256'],bpb=m['val_bpb'])
                checkpoint(root,item)
                observations.append(item)
            rows.append(dict(x=x,y=mean(o['bpb'] for o in observations),n=len(seeds),models=observations))
        table = dict(domain=domain, axes=spec['axes'], description=spec['description'], budget=spec['budget'],
                     provenance=dict(profile=profile,training=identity(run),train_seeds=seeds), rows=rows)
        destination = root/'tables'/f'{domain}.json'
        destination.parent.mkdir(exist_ok=True)
        write(destination,table)
        print(f'Saved {size} configurations to {destination}')
