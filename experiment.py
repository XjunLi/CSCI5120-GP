"""Train language models, run new agent searches, and evaluate the selected checkpoints."""
import argparse
from pathlib import Path
import subprocess
import sys

from lab.protocol import ROOT, read, write, digest
from experiments import grid, rules
from experiments.evaluation import summarize, rescore

STUDIES = read(ROOT / "configs/studies.json")


def run_dir(path):
    path = path.resolve()
    if path.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Use a separate run directory outside results/.")
    return path


def seeds(value):
    items = list(range(*map(int, value.split(':')))) if ':' in value else list(map(int,value.split(',')))
    if not items or min(items)<0 or len(set(items))!=len(items):
        raise ValueError("Use a non-empty sequence of distinct non-negative seeds.")
    return items


def run_search(args):
    run = run_dir(args.run)
    tables = ROOT / "results/hypothesis_domains" if args.published else run / "tables"
    path = tables / (args.study+'.json')
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Train the grid first, or explicitly use --published.")
    table = read(path)
    if table['domain'] != args.study or table['axes']!=STUDIES[args.study]['axes']:
        raise ValueError("The table does not match the requested study.")
    choices = args.arms.split(',')
    wanted = seeds(args.seeds)
    if args.action=='rules':
        permitted = rules.DOMAINS[args.study].CUSTOM + rules.DOMAINS[args.study].BASELINES
    else:
        permitted = ['uniform','gp','rsi','fixed','memory']
        if {'fixed','memory'}.intersection(choices) and 'rsi' not in choices:
            raise ValueError('Include rsi to supply the shared initial program.')
        choices = sorted(choices, key=permitted.index)
    if len(set(choices))!=len(choices) or any(a not in permitted for a in choices):
        raise ValueError(f'Choose distinct arms from {permitted}.')
    variant = 'rules_named' if getattr(args,'named',False) else args.action
    base = run / variant
    base.mkdir(exist_ok=True, parents=True)
    spec = dict(study=args.study, protocol=variant, seeds=wanted, arms=choices,
                budget=table['budget'], table_sha256=digest(path.read_bytes()),
                source='published' if args.published else 'trained')
    meta = base/'search.json'
    if meta.exists() and read(meta)!=spec:
        raise ValueError('This output contains a different experiment. Choose a fresh --run.')
    write(meta,spec)
    output = base/'traces'
    if args.action=='rules':
        for seed in wanted:
            folder = output/args.study/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            for arm in choices:
                dest = folder/(arm+'.json')
                if not dest.exists():
                    rules.run(table,seed,arm,args.port,args.named,dest)
    else:
        script = ROOT/'scripts/hypothesis_search/loop.py'
        subprocess.run([sys.executable,'-B',str(script),'--tables',str(tables),
                        '--domains',args.study,'--out',str(output),'--port',str(args.port),
                        '--arms',','.join(choices),'--seeds',','.join(map(str,wanted))],check=True)
    summarize(base,table,spec)
    if args.action=='program' and {'fixed','rsi','uniform'}.issubset(choices):
        subprocess.run([sys.executable,'-B',str(script.with_name('analysis.py')),str(output),
                        '--tables',str(tables),'--seeds',','.join(map(str,wanted)),
                        '--out',str(base/'analysis')],check=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    train=sub.add_parser('train',help='Train an entire grid from scratch, or resume a partial grid')
    train.add_argument('study', choices=STUDIES)
    train.add_argument('--profile', choices=['team','smoke'],required=True)
    train.add_argument('--limit',type=int,help='Stop after this many new training runs')
    train.add_argument('--run',type=Path,required=True)
    for action,description,default in [
        ('rules','Run fixed vs adaptive shortlist rules','fixed,evolve,uniform,gp_lcb'),
        ('program','Run frozen, instructions-only and editable programs','uniform,gp,rsi,fixed,memory')]:
        sp=sub.add_parser(action,help=description)
        sp.add_argument('study',choices=rules.DOMAINS if action=='rules' else STUDIES)
        sp.add_argument('--run',type=Path,required=True,help='Directory used for training and outputs')
        sp.add_argument('--published',action='store_true',help='Explicitly use the published grid instead of training')
        sp.add_argument('--seeds',default='5120',help='Comma list or half-open range, e.g. 5120:5130')
        sp.add_argument('--arms',default=default,help=f'Comma list. Default: {default}')
        sp.add_argument('--port',type=int,default=18931,help='Port of the local llama.cpp server')
        if action=='rules':
            sp.add_argument('--named',action='store_true')
    score=sub.add_parser('score',help='Reload the locked winners from this training run and score unseen text')
    score.add_argument('--run',type=Path,required=True)
    score.add_argument('--protocol',choices=['rules','rules_named','program'],default='rules')
    score.add_argument('--shard',type=Path,help='ClimbMix shard 06542, required for team')
    args=cli.parse_args()
    if not __debug__:
        cli.error('Run without -O.')
    if args.action=='train':
        if args.limit is not None and args.limit<=0:
            cli.error('--limit must be positive')
        grid.train_grid(args.study,STUDIES[args.study],args.profile,run_dir(args.run),args.limit)
    elif args.action=='score':
        rescore(run_dir(args.run),args.protocol,args.shard)
    else:
        run_search(args)


if __name__=='__main__':
    main()
