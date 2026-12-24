"""Matrix-only ablations. Other parameters retain the pinned AdamW implementation."""
import torch
from pytorch_optimizer import Lion, SOAP
from lab import trainer
from lab.protocol import source
from types import MethodType
from functools import lru_cache

class SameBatchSOAP(SOAP):
    @torch.no_grad()
    def step(self):
        if 'step' not in self.param_groups[0]:
            super().step()  # library initialization only, no matrix update
            assert self.param_groups[0]['step']==1
        super().step()

    def update_pre_conditioner(self, grad, state, step, **kwargs):
        if step != 1:  # batch 1 already entered GG at initialization (index 0)
            super().update_pre_conditioner(grad, state, step, **kwargs)

@lru_cache(None)
def ablation(name):
    # Keep upstream aspect scaling, momentum ramp, and Polar Express identical.
    body=source('train.py').decode()
    body=body[body.index('def muon_step_fused('):body.index('    # Cautious weight decay + parameter update')]
    if name=='muon_pe':
        body=body[:body.index('    # NorMuon variance reduction')]
    body+='    stacked_params.sub_(lr_t * g + lr_t * wd_t * stacked_params)\n'
    cls=trainer.upstream_gpt()[0].setup_optimizer.__globals__['MuonAdamW']
    import types
    fn=cls._step_muon
    scope=fn.__globals__.copy()
    exec(compile(body,'muon_ablation','exec'),scope)
    return types.FunctionType(fn.__code__,scope)

class Pair:
    def __init__(self, auxiliary, matrix):
        self.auxiliary=auxiliary
        self.matrix=matrix
        self.param_groups=auxiliary.param_groups+matrix.param_groups
    def step(self):
        self.auxiliary.step()
        self.matrix.step()

def make(model,c):
    name=c['optimizer']
    lr=c['matrix_lr']
    opt=model.setup_optimizer(embedding_lr=.6,matrix_lr=lr,weight_decay=c['weight_decay'])
    groups=[g for g in opt.param_groups if g['kind']=='muon']
    if name=='enhanced': return opt
    if name in ('normuon','muon_pe'):
        opt._step_muon=MethodType(ablation(name),opt)
        return opt
    if name=='adamw':
        for g in groups:
            g.update(kind='adamw',betas=(.8,.95),eps=1e-10,initial_lr=lr)
        return opt
    opt.param_groups=[g for g in opt.param_groups if g['kind']=='adamw']
    params=[p for g in groups for p in g['params']]
    ctor={'lion':Lion,'soap':SameBatchSOAP}[name]
    matrix=ctor(params,lr=lr,weight_decay=c['weight_decay'])
    for g in matrix.param_groups:
        g.update(kind=name,initial_lr=lr)
    return Pair(opt,matrix)
