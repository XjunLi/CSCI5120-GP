"""Extended blocks, independent of the frozen course implementation."""
import itertools, math, types
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab import trainer
from lab.protocol import baseline,TRACKS,source
original=trainer.build_model
axes=dict(kv_heads=[1,2,4],window_pattern=['L','SL','SSSL','SSSSLL'],mlp=['relu2','gelu','swiglu','relu','silu'],expansion=[2,3,4],
          value_gate=['learned','constant','shared','channel','silu','output'])
def design(profile='team'):
    return [baseline(profile)|dict(zip(axes,values)) for values in itertools.product(*axes.values())]

class Feed(nn.Module):
    def __init__(self,m,width,factor,act):
        super().__init__()
        self.act=act
        if factor==4:
            self.c_fc,self.c_proj=m.c_fc,m.c_proj
        else:
            self.c_fc=nn.Linear(width,width*factor,bias=False)
            self.c_proj=nn.Linear(width*factor,width,bias=False)
            bound=math.sqrt(3/width)
            nn.init.uniform_(self.c_fc.weight,-bound,bound)
            nn.init.zeros_(self.c_proj.weight)
        if act=='swiglu':self.gate=nn.Linear(width,width*factor,bias=False)
    def forward(self,x):
        y=self.c_fc(x)
        if self.act=='swiglu':y=F.silu(self.gate(x))*y
        elif self.act=='relu2':y=F.relu(y).square()
        else:y={'relu':F.relu,'gelu':F.gelu,'silu':F.silu}[self.act](y)
        return self.c_proj(y)

def forward(self,x,ve,cos_sin,window_size):
    B,T,C=x.shape
    q=self.c_q(x).view(B,T,self.n_head,self.head_dim)
    k=self.c_k(x).view(B,T,self.n_kv_head,self.head_dim)
    v=self.c_v(x).view_as(k)
    g=self.ve_gate(x[...,:self.ve_gate_channels])
    if self.variant=='output':
        v=v+ve.view_as(v)
    else:
        z=1+F.silu(g) if self.variant=='silu' else 2*torch.sigmoid(g)
        z=z.view_as(v) if self.variant=='channel' else z.unsqueeze(-1)
        v=v+z*ve.view_as(v)
    rope=self.__class__.forward.__globals__['apply_rotary_emb']
    norm=self.__class__.forward.__globals__['norm']
    q,k=[norm(rope(t,*cos_sin)) for t in (q,k)]
    y=trainer.Attention.flash_attn_func(q,k,v,causal=True,window_size=window_size)
    if self.variant=='output': y=y*(2*torch.sigmoid(g)).unsqueeze(-1)
    return self.c_proj(y.contiguous().view(B,T,-1))

def build(c,profile,device):
    if c.get('expansion',4)==4 and c['mlp'] in TRACKS['blocks']['mlp'] and c['value_gate'] in ('learned','constant'):
        return original(c,profile,device)
    variant=c['value_gate']
    model=original(c|dict(mlp='relu2'),profile,device)
    for b in model.transformer.h:
        b.mlp=Feed(b.mlp,b.attn.n_embd,c['expansion'],c['mlp']).to(device)
    for b in model.transformer.h:
        a=b.attn
        if a.ve_gate is None or variant in ('learned','constant'):continue
        dim={'shared':1,'silu':a.n_kv_head,'output':a.n_head,'channel':a.n_kv_head*a.head_dim}[variant]
        with torch.random.fork_rng(devices=[]):
            a.ve_gate=nn.Linear(a.ve_gate_channels,dim,bias=False).to(device)
        nn.init.zeros_(a.ve_gate.weight)
        a.variant=variant
        a.forward=types.MethodType(forward,a)
    return model

trainer.build_model=build
