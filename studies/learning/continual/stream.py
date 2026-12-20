"""Continual conditional permutation retrieval, 4 pre-norm blocks."""
import json,time,hashlib,sys,os,random,math,gc
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from layer import CompactEncoderLayer
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
D=128;B=64;V=32;R=8;K=6
device='cuda'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dump(f,x):
    tmp=Path(f+'.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False))
    tmp.replace(f)
def load(f):return json.loads(Path(f).read_text())
def clock():
    torch.cuda.synchronize()
    return time.perf_counter()
def make(seed,partition=0):
    rng=np.random.default_rng(seed+100000*partition)
    perms=[]
    while len(perms)<R:
        p=rng.permutation(K)
        if all((p!=o).sum()>=3 for o in perms):perms.append(p)
    perms=np.array(perms)
    lens=[256]+rng.permutation([96,112,128,144,160,176,192]).tolist()
    def sample(ids):
        sh=ids.shape
        ids=ids.ravel();n=len(ids)
        val=rng.random((n,V),dtype=np.float32).argsort(1)[:,:K]
        q=rng.integers(K,size=n)
        y=val[np.arange(n),perms[ids,q]]
        return np.column_stack([val,V+ids,V+R+q,y]).reshape(*sh,K+3)
    tr=[];same=[];panels=[];final=[]
    for j,n in enumerate(lens):
        ids=np.full((n,B),j)
        if j:ids[:,3*B//4:]=rng.integers(j,size=(n,B//4))
        x=sample(ids)
        z=x.copy()
        if j:
            z[:,:3*B//4,K]=V+j-1
            q=z[:,:3*B//4,K+1]-V-R
            z[:,:3*B//4,-1]=np.take_along_axis(z[:,:3*B//4,:K],perms[j-1,q][...,None],-1)[...,0]
        tr.append(x);same.append(z)
        panels.append(sample(np.full(256,j)))
        final.append(sample(np.full(512,j)))
    return [torch.tensor(a,device=device,dtype=torch.long) for a in (np.concatenate(tr),np.concatenate(same),np.stack(panels),np.stack(final))],lens,perms.tolist()

class Reader(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,entry,initial,delta):
        ctx.save_for_backward(delta)
        return h
    @staticmethod
    def backward(ctx,d):
        correction=d*ctx.saved_tensors[0]
        return d,correction,-correction,None
def stack(blocks,h,mask,delta=None,inspect=False):
    start=h
    ws=[]
    for l,b in enumerate(blocks):
        entry=h
        for f in (lambda z:b.selfatt(b.pre(z),mask),b.ff):
            x=Reader.apply(h,entry,start,delta) if l and delta is not None else h
            w=f(x)
            if inspect:ws.append(w)
            h=h+w
    return h,ws
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(V+R+K,D)
        self.pos=nn.Parameter(torch.empty(K+2,D))
        self.blocks=nn.ModuleList([CompactEncoderLayer(D,4,D*4) for _ in range(4)])
        self.final=nn.LayerNorm(D)
        nn.init.normal_(self.token.weight,std=.02);nn.init.normal_(self.pos,std=.02)
        self.register_buffer('mask',torch.ones(K+2,K+2,dtype=torch.bool).tril())
    def forward(self,x,delta=None,inspect=False):
        h=self.token(x[:,:-1])+self.pos
        h,ws=stack(self.blocks,h,self.mask,delta,inspect)
        z=F.linear(self.final(h[:,-1]),self.token.weight[:V])
        return (z,ws) if inspect else z

def probe(m,x,full=True):
    z,w=m(x,inspect=True)
    loss=F.cross_entropy(z,x[:,-1],reduction='sum')
    gs=torch.autograd.grad(loss,w)
    g=torch.stack([a.mT@b.detach() for a,b in zip(gs,w)],1).flatten(2)
    u=F.normalize(g,dim=-1)
    c=u@u.mT
    if full:return c,(u@u.view(-1,32,8,u.shape[-1]).roll(1,1).reshape_as(u).mT)
    off=torch.arange(8,device=x.device)//2
    return (c*(off[:,None]>off[None,:])).sum()/len(x)/24

@torch.no_grad()
def score(m,x):
    z=m(x.flatten(0,1))
    y=x[:,:,-1].reshape(-1)
    nll=F.cross_entropy(z,y,reduction='none').reshape(len(x),-1).mean(1)
    acc=(z.argmax(1)==y).float().reshape(len(x),-1).mean(1)
    return torch.stack([nll,acc],-1)
def optim(m):return torch.optim.AdamW(m.parameters(),lr=.0015,betas=(.9,.95),weight_decay=.01,fused=True)
def capture(f):
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):f()
    torch.cuda.current_stream().wait_stream(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=f()
    return graph,out
def setup(m,b,delta):
    def grad():
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=F.cross_entropy(m(b,delta),b[:,-1])
        loss.backward()
        return loss
    return capture(grad)
def update(m,b,x,g,opt):
    b.copy_(x);g.replay()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
def offsets(n):return [0,4,8,16,32,64,n]
def cleanup():
    gc.collect();torch.cuda.empty_cache()
