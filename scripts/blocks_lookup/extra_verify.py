from verify import *
from extra import Named,variants,dest
def check():
    scores=load42()
    records=[]
    picks={}
    for group,methods in {**variants,'native':EXTERNAL}.items():
        for s in (SEEDS[:3] if group=='native' else SEEDS):
            for a in methods:
                native=group=='native'
                d=Domain(s,plan['design']) if native else Named(s,group)
                record=read(dest/group/(f'{s}/{a}.json' if native else f'{s}-{a}.json'))
                assert record['seed']==s and record['arm']==a and len(record['history'])==20
                if native:
                    assert record['complete'] and record['receipts']==20 and record['protocol']==sha(dest/'native/protocol.json')
                else:assert record['protocol']==sha(dest/'protocol.json')
                h=[]
                state=blank()
                for t,r in enumerate(record['history'],1):
                    task=d.task(a,h,state)
                    wire=r['wire']
                    assert wire['seed']==task['seed'] and wire['model']==MODEL
                    i,fields=d.parse(task,wire['answer'])
                    assert i==r['index'] and r['code']==d.codes[i] and r['bpb']==scores[i] and t==r['turn']
                    if native:
                        assert wire['prior_results']==t-1 and wire['received_last']==(t>1)
                        assert r['proposal']==wire['answer'] and r['receipt']==f'Trial {t}: {d.codes[i]} BPB={scores[i]:.7f}'
                        h.append(r)
                    else:
                        assert wire['input_digest']==hashlib.sha256(task['prompt'].encode()).hexdigest()
                        if a in EXTERNAL:assert wire['native_version']==read(specpath)['versions'][a]
                        fields.update(wire=wire,effective=task['effective'],pool=task['pool'])
                        state=update(d,a,h,state,i,scores,fields)
                        assert r==h[-1]
                    assert r['best']==min(x['bpb'] for x in h)
                    records.append([group,s,a,t,i,r['code'],r['bpb'],r['best']])
                assert record['nominee']==min(h,key=lambda x:x['bpb'])['index']
                picks[f'{group}-{s}-{a}']=record['nominee']
    assert len(records)==4160 and len(picks)==208
    save('extra/queries','group seed arm turn index code bpb best',records)
    lock=dest/'locked.json'
    obj=dict(protocol=sha(specpath),nominees=picks,models={str(i):table(42,i)[0]['model_sha256'] for i in sorted(set(picks.values()))})
    if lock.exists():assert read(lock)==obj
    else:dump(lock,obj)
    print(len(records),len(picks),len(obj['models']))
if __name__=='__main__':check()
