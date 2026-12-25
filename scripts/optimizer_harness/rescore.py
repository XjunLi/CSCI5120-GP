import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from lab.corpus import documents, prefix
from lab.trainer import evaluate, training_device
from runtime import DATA


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shard',type=Path,required=True)
    parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    files=json.loads((DATA/'holdout.json').read_text())['files']
    models=json.loads((DATA/'locked_nominees.json').read_text())['selections']
    if sha256(args.shard.read_bytes()).hexdigest()!=files['shard_06542.parquet']['sha256']:
        raise ValueError('Unexpected ClimbMix shard')
    blocks=['dev','confirm']+[f'new{i}' for i in range(1,9)]
    dev=training_device('team')
    with tempfile.TemporaryDirectory() as directory:
        data=Path(directory)
        docs=documents(args.shard)
        for name in blocks:
            block='\n'.join(prefix(docs,131072)).encode('utf8')
            file=name+'.txt'
            if sha256(block).hexdigest()!=files[file]['sha256']:
                raise ValueError(f'Unexpected split {file}')
            (data/file).write_bytes(block)
        with args.output.open('x',encoding='utf8',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['index','model_sha256',*blocks,'fresh'])
            nbytes=[files[b+'.txt']['bytes'] for b in blocks[2:]]
            for trial,digest in models.items():
                ckpt=args.artifacts/f'{int(trial):04d}.ptz'
                vals=[evaluate(ckpt,digest,data,name,dev) for name in blocks]
                fresh=sum(x*y for x,y in zip(vals[2:],nbytes))/sum(nbytes)
                writer.writerow([int(trial),digest,*vals,fresh])
                f.flush()


if __name__=='__main__':
    main()
