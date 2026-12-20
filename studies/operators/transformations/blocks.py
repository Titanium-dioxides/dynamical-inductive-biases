"""Intra-event transformer blocks and grouped initialization."""
import torch
import torch.nn.functional as F
from torch import nn
from stories import *
import os, math
from cooperation import RATES, evidence, modulate
D=int(os.getenv("WIDTH","64"))
L=3
H=D*3
C=6
def init(seed,device):
    rng=np.random.default_rng(13*seed+257)
    def w(i,j,k=1.):return rng.standard_normal((i,j),dtype=np.float32)*(k/np.sqrt(float(i)).item())
    p=[w(T,D,.6),w(V,D,2.),w(D,V)]
    for _ in range(L):
        p.extend([w(D,3*D),w(D,D,.6),w(D,H),w(H,D,.6)])
    return [nn.Parameter(torch.tensor(a,device=device)[None].repeat(C,1,1)) for a in p]
def block(p,i,h):
    # Shape [model, independent sentence, token, width].
    m,b,t,d=h.shape
    qkv,o,u,v=p[3+4*i:7+4*i]
    z=F.layer_norm(h,(D,))
    q,k,x=torch.bmm(z.reshape(m,b*t,D),qkv).reshape(m*b,t,3,D//32,32).permute(2,0,3,1,4).unbind()
    z=F.scaled_dot_product_attention(q,k,x,is_causal=True)
    h=h+torch.bmm(z.transpose(1,2).reshape(m,b*t,D),o).reshape(m,b,t,D)
    pre=F.layer_norm(h,(D,)).reshape(m,b*t,D)
    return h,F.gelu(torch.bmm(pre,u)).float().reshape(m,b,t,H),v
def tokens(p,x):
    m,b,t=x.shape
    with torch.autocast('cuda',enabled=False):
        word=torch.eye(V,device=x.device)[x.reshape(m,b*t)]
        return torch.bmm(word,p[1]).reshape(m,b,t,D)+p[0][:,None,:t]
def decode(p,h):
    m,b,t,d=h.shape
    return torch.bmm(F.layer_norm(h,(D,)).reshape(m,b*t,D),p[2]).reshape(m,b,t,V)

