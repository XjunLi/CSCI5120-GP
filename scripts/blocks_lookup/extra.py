import study
from study import *
dest=RUN/'extra'
variants={'named':CUSTOM+EXTERNAL,'named_gp':EXTERNAL}
class Named(Domain):
    def __init__(self,seed,variant):
        super().__init__(seed,plan['design'])
        self.variant=variant
        legend=' '.join(k+': '+', '.join(f'{x}={v}' for x,v in a.items())+'.' for k,a in zip(KEYS,self.axes))
        self.catalog=self.catalog.replace('Levels are anonymized.',legend+' S means short and L means long. Keep using the four-character codes.')
    def task(self,arm,h,state):
        return super().task('fixed' if self.variant=='named_gp' else arm,h,state)
if __name__=='__main__':
    config=dest/'protocol.json'
    primary=read(specpath)
    ps=dict(main=sha(specpath),variants=variants,source=sha(Path(__file__)),named='Map all four axes explicitly; unchanged codes.',gp='Same 16-candidate fixed GP shortlist for all six CLIs.',status='exploratory after original evaluation')
    with FileLock(str(RUN/'extra.lock')):
        if not config.exists():dump(config,ps)
        assert read(config)==ps
    assert versions(EXTERNAL)==primary['versions']
    assert http('/props')['model_alias']==MODEL
    study.specpath=config
    srv=make_server()
    scores=load42()
    try:
        for a in CUSTOM+EXTERNAL:
            for seed in SEEDS:
                for v in list(variants)[::1 if seed%2==0 else -1]:
                    if a not in variants[v]:continue
                    study.out=dest/v
                    study.out.mkdir(exist_ok=True,parents=True)
                    try:
                        with FileLock(str(study.out/f'{seed}-{a}.lock'),timeout=0):
                            trajectory(Named(seed,v),a,srv,scores,primary['versions'])
                    except Timeout:continue
    finally:srv.shutdown()
