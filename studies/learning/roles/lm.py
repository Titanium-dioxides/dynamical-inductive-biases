"""Causal-LM training runner for the locked FLD protocol. Run in the experiment directory."""
import csv, math, json, hashlib, time, os, sys, random, platform, subprocess, gc
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from packed import LocalStep,DONOR_ALPHA
from rule import strength,encoder_response
from layer import CompactEncoderLayer

GPU='cuda'
torch.set_num_threads(1)
DTYPE=torch.bfloat16
D=256
V=4096
B=16
T=256
MB=8


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,data):
    p=Path(path)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)


def train_stream(seed,steps):
    rng=np.random.default_rng(seed)
    lengths=np.load('train_lens.npy')
    docs=np.split(np.load('train.npy'),lengths.cumsum()[:-1])
    size=steps*B*T+1
    parts=[]
    while sum(map(len,parts))<size:
        parts.extend(docs[i] for i in rng.permutation(len(docs)))
    a=torch.from_numpy(np.concatenate(parts)[:size]).long().to(GPU)
    return a.unfold(0,T+1,T).view(steps,B,T+1)


def eval_stream(name):
    data=torch.from_numpy(np.load(name+'.npy')).long().to(GPU)
    n=data.numel()-1
    extra=(-n)%(B*T)
    seq=F.pad(data,(0,extra)).unfold(0,T+1,T).view(-1,B,T+1)
    y=seq[:,:,1:].clone(memory_format=torch.contiguous_format)
    if extra:y.view(-1)[-extra:]=-100
    x=seq[:,:,:-1]
    assert x.min()>=0 and x.max()<V and (y!=-100).sum()==n
    assert torch.equal(y.flatten()[:n],data[1:]) and torch.equal(x.flatten()[:n],data[:-1])
    return x,y,n


class CausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(V,D)
        self.pos=nn.Parameter(torch.empty(T,D))
        self.blocks=nn.ModuleList(CompactEncoderLayer(D,4,4*D) for _ in range(6))
        self.final=nn.LayerNorm(D)
        nn.init.normal_(self.token.weight,std=.02)
        nn.init.normal_(self.pos,std=.02)
        self.register_buffer('mask',torch.ones(T,T,dtype=torch.bool).tril(),persistent=False)

    def forward(self,x):
        h=self.token(x)+self.pos[:x.size(1)]
        for layer in self.blocks:
            h=layer(h,self.mask[:x.size(1),:x.size(1)])
        return F.linear(self.final(h),self.token.weight)


def schedule(t,peak):
    return peak*(t/64 if t<=64 else .55+.45*math.cos(math.pi*(t-64)/1984))


class Variants(LocalStep):
    def __init__(self,blocks,method,seed):
        super().__init__(blocks,.5 if method=='hand_050' else (-DONOR_ALPHA if method=='inverted' else DONOR_ALPHA))
        self.method=method
        self.rng=torch.Generator(device=GPU).manual_seed(seed+6888)

    @torch.no_grad()
    def step(self,opt):
        if self.method not in ('shuffle','power1') or not self.t or self.t%8:
            return super().step(opt)
        # Refresh call on steps 9,17,...; none is a correction step.
        a=F.normalize(self.stack(opt),dim=-1)
        q=a@a.mT
        q.diagonal(dim1=-2,dim2=-1).zero_()
        if self.method=='shuffle':q.pow_(3)
        s=q.abs().sum(-1,keepdim=True).clamp_min(1.e-6).rsqrt()
        self.r=q.mul_(s).mul_(s.mT).mul_(-self.alpha)
        if self.method=='shuffle':
            p=torch.rand(q.shape[:2],device=GPU,generator=self.rng).argsort(1)
            self.r=self.r.gather(1,p.unsqueeze(-1).expand_as(q)).gather(2,p.unsqueeze(1).expand_as(q))
        self.t+=1
        opt.step()


class Engine:
    def __init__(self,seed,method,peak,graph=True):
        torch.manual_seed(seed)
        self.model=CausalLM().to(GPU)
        self.method,self.seed,self.peak=method,seed,peak
        self.ctrl=None
        args=dict(lr=peak,weight_decay=.01)
        if method=='muon':
            mats=[p for name,p in self.model.named_parameters() if name.startswith('blocks.') and p.ndim==2]
            ids=set(map(id,mats))
            others=[p for p in self.model.parameters() if id(p) not in ids]
            assert len(mats)==24 and len(mats)+len(others)==len(list(self.model.parameters()))
            self.opts=[torch.optim.Muon(mats,**args,adjust_lr_fn='match_rms_adamw',momentum=.95,ns_steps=5,nesterov=True),
                       torch.optim.AdamW(others,**args,betas=(.9,.95),fused=True)]
        else:
            self.opts=[torch.optim.AdamW(self.model.parameters(),**args,betas=(.9,.95),fused=True)]
            if method!='adamw':
                self.ctrl=Variants(self.model.blocks,method,seed)
        self.batch=torch.zeros(B,T+1,dtype=torch.long,device=GPU)
        self.graph=None
        if graph:
            s=torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):self.backward()
            torch.cuda.current_stream().wait_stream(s)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss=self.backward()

    def backward(self):
        self.model.zero_grad(set_to_none=True)
        loss=0.
        for data in self.batch.split(MB):
            with torch.autocast('cuda',dtype=DTYPE,enabled=DTYPE!=torch.float32):
                part=F.cross_entropy(self.model(data[:,:-1]).flatten(0,1),data[:,1:].reshape(-1))/(B//MB)
            part.backward()
            loss=loss+part.detach()
        return loss

    def step(self,t,data):
        self.batch.copy_(data)
        if self.graph is None:
            loss=self.backward()
        else:
            self.graph.replay()
            loss=self.loss
        grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        for opt in self.opts:opt.param_groups[0]['lr']=schedule(t,self.peak)
        if self.ctrl is None:
            for opt in self.opts:opt.step()
        else:self.ctrl.step(self.opts[0])
        return loss,grad

    @torch.no_grad()
    def evaluate(self,part):
        x,y,n=part
        total=torch.zeros((),dtype=torch.float64,device=GPU)
        for a,b in zip(x,y):
            with torch.autocast('cuda',dtype=DTYPE,enabled=DTYPE!=torch.float32):
                z=self.model(a)
                total.add_(F.cross_entropy(z.flatten(0,1),b.flatten(),reduction='sum'))
        score=total.item()/n
        if not math.isfinite(score):raise FloatingPointError('nonfinite validation NLL')
        return score

    def state(self,t):
        return dict(t=t,seed=self.seed,method=self.method,peak=self.peak,model=self.model.state_dict(),
                    opts=[o.state_dict() for o in self.opts],
                    ctrl=self.ctrl.state_dict() if self.ctrl else None,
                    random=self.ctrl.rng.get_state() if self.ctrl else None)

    def restore(self,state):
        self.model.load_state_dict(state['model'])
        for o,z in zip(self.opts,state['opts']):o.load_state_dict(z)
        if self.ctrl:
            self.ctrl.load_state_dict(state['ctrl'])
            self.ctrl.rng.set_state(state['random'].cpu())


def usage():
    return dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def preflight():
    print('Environment',torch.__version__,torch.cuda.get_device_name(),DTYPE,flush=True)
    assert digest('policy.pt')=='6d66fb7de516a084b099bf521180125bcb4426dad24ad0116e53a426fdcadc46'
    assert abs(strength(encoder_response('policy.pt'))-DONOR_ALPHA)<1e-6
    data=train_stream(10000,140)
    assert torch.equal(data[0,:-1,1:][:,-1],data[0,1:,0])
    assert data.shape==(140,B,T+1) and data[0,-1,-1].item()==data[1,0,0].item()
    assert torch.equal(data[0,:,1:].flatten()[:-1],data[0,:,:-1].flatten()[1:])
    meta=json.loads(Path('data.json').read_text())
    for k,v in meta['parts'].items():
        assert digest(k+'.npy')==v['sha'] and digest(k+'_lens.npy')==v['lengths']
    for key in ('tune','monitor','test'):eval_stream(key)
    env=dict(torch=str(torch.__version__),python=platform.python_version(),cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],dtype=str(DTYPE),micro=MB,
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()[0],
        files={p:digest(p) for p in ['lm.py','packed.py','layer.py','rule.py','runs.csv','data.json','PLAN.md','policy.pt']})
    ref=Engine(10000,'adamw',.001,False)
    env['params']=sum(p.numel() for p in ref.model.parameters())
    with torch.no_grad():
        x=data[0,:2,:-1].clone()
        y=x.clone()
        y[:,125:]=(x[:,125:]+101)%V
        a,b=ref.model(x),ref.model(y)
        assert torch.equal(a[:,:125],b[:,:125]) and not torch.equal(a[:,125:],b[:,125:])
    local=Engine(10000,'local',.001)
    def equal(a,b):
        return all(torch.equal(p,q) for p,q in zip(a.model.parameters(),b.model.parameters()))
    assert equal(local,ref)
    for t in range(1,11):
        old=[p.detach().clone()*(1-schedule(t,.001)*.01) for p in local.model.parameters()] if t==10 else None
        local.step(t,data[t-1])
        ref.step(t,data[t-1])
        if t<10:
            if not equal(local,ref):
                raise AssertionError('Graph vs eager mismatch at '+str(t))
    assert not equal(local,ref)
    err=max(float(((a-b.detach()).norm()-(a-c.detach()).norm()).abs()/(a-c.detach()).norm().clamp_min(1.e-8))
            for a,b,c in zip(old,local.model.parameters(),ref.model.parameters()) if b.ndim==2)
    assert err<2.e-5,err
    env['max_norm_error']=err
    checkpoint=deepcopy(local.state(10))
    other=Engine(10000,'local',.001)
    other.restore(checkpoint)
    for t in range(11,19):
        local.step(t,data[t-1])
        other.step(t,data[t-1])
    assert equal(local,other) and torch.equal(local.ctrl.r,other.ctrl.r)
    print('PASS causal, labels, eager/graph, 9 steps, norm, resume',err,env['params'],flush=True)
    del local,other,ref,checkpoint,old,a,b
    cleanup()
    env['bench']={}
    for m in ['adamw','local','muon']:
        torch.cuda.reset_peak_memory_stats()
        model=Engine(10000,m,.001)
        for t in range(1,31):model.step(t,data[t-1])
        start=sync()
        for t in range(31,131):loss,grad=model.step(t,data[t-1])
        elapsed=sync()-start
        z=dict(**usage(),loss=loss.item(),grad=grad.item(),tokens_per_s=409600/elapsed)
        assert math.isfinite(z['loss']+z['grad'])
        env['bench'][m]=z
        print(m,z,flush=True)
        del model
        cleanup()
    dump('preflight.json',env)


if __name__=='__main__':
    preflight()


