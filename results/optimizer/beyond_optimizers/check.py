import torch
from methods import make, SameBatchSOAP
from lab.trainer import build_model
from lab.protocol import baseline
for name in ('soap','lion','muon_pe','normuon','enhanced','adamw'):
    torch.manual_seed(42)
    cfg=dict(baseline('team'),optimizer=name,matrix_lr=.001)
    model=build_model(cfg,'team',torch.device('cuda'))
    opt=make(model,cfg)
    ps=list(model.transformer.h.parameters())
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in model.parameters()}
    assert sum(len(g['params']) for g in opt.param_groups)==len(list(model.parameters()))
    for i in range(11):
        for p in model.parameters(): p.grad=torch.randn_like(p)
        old=ps[0].detach().clone()
        opt.step()
        assert torch.isfinite(ps[0]).all() and not torch.equal(old,ps[0])
        if name=='soap' and i==0:
            p=ps[0]
            assert torch.allclose(opt.matrix.state[p]['GG'][0],.05*(p.grad@p.grad.T),rtol=1e-4,atol=1e-5)
    print(name,'11 matrix updates ok')
