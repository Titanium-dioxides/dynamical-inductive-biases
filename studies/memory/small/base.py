"""Per-channel forward inertia. No retained attention tensors or nonlocal reader."""
import torch
import torch.nn.functional as F
from torch import nn
from stories import *
import os, math
from cooperation import RATES, evidence, modulate
D=int(os.getenv("WIDTH","128"))
L=3
H=D*3
SEEDS=(91301,91302,91303)
AGES=(0,1024,4096,12288,24576,36864,49152)
RULES=('off','linked','rotor')
M=3*len(SEEDS)
RHOS=list(RATES)
ANGLE=2*math.pi/16
def initall(device):
    groups=[init(seed,device) for seed in SEEDS]
    return [nn.Parameter(torch.cat([g[k] for g in groups])) for k in range(len(groups[0]))]
def init(seed,device):
    rng=np.random.default_rng(13*seed+257)
    def w(i,j,k=1.):return rng.standard_normal((i,j),dtype=np.float32)*(k/np.sqrt(float(i)).item())
    p=[w(T,D,.6),w(V,D,2.),w(D,V)]
    for _ in range(L):
        p.extend([w(D,3*D),w(D,D,.6),w(D,H),w(H,D,.6)])
    return [nn.Parameter(torch.tensor(a,device=device)[None].repeat(3,1,1)) for a in p]
def layers(logits):
    return logits.softmax(-1)

def kernel(device,theta=ANGLE):
    time=torch.arange(S,device=device)
    lag=time[:,None]-time[None,:]-1
    rho=torch.tensor(RHOS,device=device)[:,None,None]
    base=(lag>=0).float()*(1-rho)*rho.pow(lag.clamp_min(0))
    angle=lag*theta
    return base,base[2]*(angle.cos()-1),base[2]*angle.sin(),torch.tensor([0.,1.,1.]*len(SEEDS),device=device)
def turn(v):
    a,b=v[...,::2],v[...,1::2]
    return torch.stack((-b,a),-1).flatten(-2)
def gate(a,fac):
    return modulate(a,fac.clamp(-1.,1.),"linked")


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
def activity(a):
    return evidence(a,"linked")

def tokens(p,x):
    m,b,t=x.shape
    with torch.autocast('cuda',enabled=False):
        word=torch.eye(V,device=x.device)[x.reshape(m,b*t)]
        return torch.bmm(word,p[1]).reshape(m,b,t,D)+p[0][:,None,:t]
def residual(h,a,v,fac):
    m,b,t,_=h.shape
    gated=gate(a,fac)
    return h+torch.bmm(gated.reshape(m,b*t,H),v).reshape(m,b,t,D)
def decode(p,h):
    m,b,t,d=h.shape
    return torch.bmm(F.layer_norm(h,(D,)).reshape(m,b*t,D),p[2]).reshape(m,b,t,V)

def train_forward(p,x,weights,filt):
    # Exact unrolling by a strictly causal temporal convolution at each layer.
    m,b,s,t=x.shape
    h=tokens(p,x.reshape(m,b*s,t))
    patterns=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        q=activity(a).reshape(m,b,s,H)
        patterns.append(q.detach())
        base,c,sine,mask=filt
        coeff=(weights[:,l,:,None,None]*base[None]).sum(1)*mask[:,None,None]
        xq=q.transpose(1,2).reshape(m,s,b*H)
        trace=torch.bmm(coeff,xq).reshape(m,s,b,H)
        # Correct only the slow edge term. Past lag 0 is the most recent write.
        r=q[2::3,:,:,H//2:].transpose(1,2).reshape(m//3,s,b*(H//2))
        extra=(c@r+sine@turn(r)).reshape(m//3,s,b,H//2)
        trace=trace.float()
        trace[2::3,:,:,H//2:]=trace[2::3,:,:,H//2:]+weights[2::3,l,2,None,None,None]*extra
        trace=trace.transpose(1,2).reshape(m,b*s,H)
        h=residual(h,a,v,trace)
    return decode(p,h).reshape(m,b,s,t,V),patterns

@torch.no_grad()
def advance(p,x,weights,state=None,read=False,theta=ANGLE):
    m,b,t=x.shape
    h=tokens(p,x)
    rho=h.new_tensor(RHOS)[None,None,:,None]
    nxt=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        old=state[l] if state is not None else h.new_zeros(m,b,3,H)
        fac=(old*weights[:,l,None,:,None]).sum(-2)
        fac[::3]=0
        if not read:
            y=rho*old+(1-rho)*activity(a)[:,:,None]
            r=old[2::3,:,2,H//2:]
            y[2::3,:,2,H//2:]+=RHOS[-1]*((math.cos(theta)-1)*r+math.sin(theta)*turn(r))
            y[::3]=0
            nxt.append(y)
        h=residual(h,a,v,fac)
    if read:return decode(p,h)[:,:,-1]
    return torch.stack(nxt)

