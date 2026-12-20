import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from base import H,L,T,V,D,RATES,tokens,block,activity,decode,init
from dynamic import add, online
from ordered import documents,ordered_batches
from pathlib import Path
import os,json,hashlib

ARMS=('carry','drop05','drop20','reset','fixed05')
DROP=(0.,.05,.2,1.,.05)
M=len(ARMS)
B,W,DOC=12,16,512
TOTAL=393216
WINDOW=2048
AGES=(0,16384,32768,65536,131072,196608,262144,327680,393216)
SEEDS=tuple(range(95101,95113))
def mix(a):
    return torch.cat((a[:-1].softmax(-1),torch.full_like(a[-1:],1/3)))

def stream(seed,index,win):
    assert win*W%DOC==0
    raw=documents([274148,seed,index],win*W//DOC,DOC,B)
    x,mask=ordered_batches(raw,W,DROP,[152991,seed,index])
    assert np.array_equal(x.reshape(len(raw),-1,B,W,5).transpose(0,2,1,3,4).reshape(raw.shape),raw)
    assert (mask[:,1]==mask[:,4]).all() and not mask[:,3].any()
    assert (mask[:,2]<=mask[:,1]).all() and (mask[:,1]<=mask[:,0]).all()
    assert not mask[::DOC//W].any() and mask[:,0].sum()==B*(win-len(raw))
    return x,mask

def kernel(s,device):
    rho=torch.tensor(RATES,device=device)
    j=torch.arange(s+1,device=device)
    lag=j[:,None]-j[None,:s]-1
    weights=(1-rho[:,None,None])*rho[:,None,None]**lag.clamp_min(0)*(lag>=0)
    return weights, rho[:,None]**j

def chunk(p,x,w,prev,keep,k,stats=None):
    m,b=keep.shape
    s=x.size(1)
    weights,decay=k
    h=tokens(p,x.reshape(1,b*s,T).expand(m,-1,-1))
    out=[]
    for l in range(L):
        old=prev[l].detach()*keep[:,:,None,None]
        h,a,v=block(p,l,h)
        q=activity(a).reshape(m,b,s,H)
        if stats is not None:
            with torch.no_grad(),torch.autocast('cuda',enabled=False):
                accum,proj=stats
                r=q.detach().flatten(1,2)
                r=r-r.mean(1,keepdim=True)
                accum[:,l].add_(r.transpose(1,2)@(r@proj)-r.square().sum(1).unsqueeze(-1)*proj)
        # Layer-specific, causal convolution including the pre-chunk trace.
        with torch.autocast('cuda',enabled=False):
            z=weights@q.unsqueeze(2)+old.unsqueeze(3)*decay[:,:,None]
            fac=(w[:,l,None,:,None,None]*z[:,:,:,:s]).sum(2)
        h,_=add(h,a,v,fac.reshape(m,b*s,H))
        out.append(z[:,:,:,-1].detach().contiguous())
    return decode(p,h).reshape(m,b,s,T,V),torch.stack(out)

def advance(a,prev,ok,ema,accum,slope,t,win,warm):
    now=F.normalize(accum.flatten(2),dim=-1)
    sim=(prev*now).sum(-1)
    ok.copy_(torch.where(sim>.9,ok+1,0))
    enabled=(ok>=4)&(t>warm)
    enabled[-1]=False
    ema.lerp_(slope/win,.25)
    a.sub_(.04*F.normalize(ema,dim=-1)*enabled[:,:,None]).clamp_(-2,2)
    prev.copy_(now)
    accum.zero_()
    slope.zero_()
    return sim,enabled

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)
def record(obj,path):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)
def digest():
    return hashlib.sha256(Path('locked.sha256').read_bytes()).hexdigest()
