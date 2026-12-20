"""Shared/private tangent coordinates, folded into effective weights after each update."""
from pathlib import Path
import sys,time,csv
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'gradient_org'))
from student import m,pack,ce,evaluate
torch.set_num_threads(3)
STEPS=192
LR=.0025
DECAY=.01
RHO=.60
WINDOW=8
THRESH=.20
ARMS=['independent','dynamic','frozen','shuffle']

def save(name,records):
    if not records:return
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def params(net):
    result={48:[],96:[]}
    for name,p in net.named_parameters():
        if p.ndim!=2 or name.startswith('emb'):continue
        # Compare channels within one matrix, never between layers.
        trans=name.endswith(('.o.weight','.ff.4.weight'))
        result[p.size(1 if trans else 0)].append((name,p,trans))
    assert [len(z) for z in result.values()]==[24,8]
    return result

def matching(scores,threshold=THRESH):
    sim=scores.clone()
    sim.diagonal(dim1=1,dim2=2).fill_(-torch.inf)
    best,other=sim.max(-1)
    i=torch.arange(sim.size(1)).expand_as(other)
    keep=(best>threshold)&(other.gather(1,other)==i)
    return torch.where(keep,other,i)

def permute(edge,gen):
    p=torch.rand(edge.shape,generator=gen).argsort(1)
    return p.argsort(1).gather(1,edge.gather(1,p))

def unscaled(direction,edge,rho=RHO):
    # P P^T U for the chart W_i = anchor_i + sqrt(1-rho) private_i
    #                               + sqrt(rho) shared_{edge(i)}.
    # An unpaired row is purely private. P is sparse; no need to materialize it.
    matched=edge.ne(torch.arange(edge.size(1)))
    other=direction.gather(1,edge.unsqueeze(-1).expand_as(direction))
    return direction+rho*other*matched.unsqueeze(-1)

def share(direction,edge,rho=RHO):
    moved=unscaled(direction,edge,rho)
    norm=lambda z:z.norm(dim=(1,2),keepdim=True)
    return moved*(norm(direction)/norm(moved).clamp_min(1.e-30))

class Channels:
    def __init__(self,items,arm,seed):
        self.items=items
        self.arm=arm
        self.gen=torch.Generator().manual_seed(seed)
        n,d=len(items),items[0][1].size(1 if items[0][2] else 0)
        self.identity=torch.arange(d).expand(n,d)
        self.edge=self.identity.clone()
        self.acc=torch.zeros(n,d,d)
        self.steps=0
        self.old=None
        self.records=[]
    def stack(self,grad=False):
        data=[p.grad if grad else p for _,p,_ in self.items]
        return torch.stack([z.T if item[2] else z for z,item in zip(data,self.items)])
    def watch(self):
        g=self.stack(True)
        a=F.normalize(g,dim=2)
        self.acc+=a@a.mT
        self.steps+=1
        if self.old is not None:
            # Previous step's intervention and hypothetical independent direction
            # evaluated on the next training batch, at current weights.
            before,after=self.old
            dot=lambda u:((g*u).sum((1,2))/(g.norm(dim=(1,2))*u.norm(dim=(1,2))).clamp_min(1e-24)).mean().item()
            self.difference+=dot(after)-dot(before)
        self.anchor=self.stack()*(1-LR*DECAY)
    def fold(self):
        # torch.optim.AdamW has produced the proposal using canonical moments.
        u=self.anchor-self.stack()
        if self.steps<=WINDOW:
            self.difference=0.
            return
        moved=share(u,self.edge)
        err=((moved.norm(dim=(1,2))-u.norm(dim=(1,2))).abs()/u.norm(dim=(1,2)).clamp_min(1e-12)).max()
        self.norm_err=max(self.norm_err,float(err))
        assert err<2e-5
        self.old=(u,moved)
        for z,(_,p,tr) in zip((self.anchor-moved).unbind(),self.items):
            p.copy_(z.T if tr else z)
    def refresh(self,seed,commit):
        sim=self.acc/WINDOW
        self.acc.zero_()
        old=self.edge
        edge=matching(sim)
        if self.arm=='shuffle':edge=permute(edge,self.gen)
        if self.arm=='frozen' and self.steps>WINDOW:edge=old
        current=edge!=self.identity
        prior=old!=self.identity
        conflict=sim.gather(2,old.unsqueeze(2)).squeeze(2)<0
        agreement=sim.gather(2,edge.unsqueeze(2)).squeeze(2)
        changed=old!=edge
        assert torch.equal(edge.gather(1,edge),self.identity)
        if self.arm=='dynamic':
            assert (agreement[current]>THRESH).all() and not (prior&conflict&~changed).any()
        if self.steps==WINDOW:self.norm_err=0.
        for category in ('attn','ff'):
            if (self.identity.size(1)==48)!=(category=='attn'):continue
            count=lambda a:int(a.sum())//2
            self.records.append(dict(seed=seed,arm=self.arm,block=category,step=self.steps,committed=int(commit),
                rows=edge.numel(),pairs=count(current),created=count(current&changed),removed=count(prior&changed),
                prior=count(prior),conflict=count(prior&conflict),cut_conflict=count(prior&conflict&changed),
                cos_sum=float(agreement[current].sum())/2,lagged_sum=float(agreement[prior&~changed].sum())/2,
                next_cos_sum=float(sim.gather(2,old.unsqueeze(2)).squeeze(2)[prior].sum())/2,
                alignment_delta=self.difference/WINDOW,norm_err=self.norm_err))
        self.difference=0.
        if commit:self.edge=edge

def run(seed,arm,batches,dev,gen,monitor=None):
    torch.manual_seed(seed)
    net=m.Model().eval()
    opt=torch.optim.AdamW(net.parameters(),lr=LR,betas=(.9,.98),weight_decay=DECAY,foreach=True)
    groups=[] if arm=='independent' else [Channels(items,arm,seed*111+d) for d,items in params(net).items()]
    curve=[];checks=[];elapsed=0.
    for step in range(STEPS+1):
        if step:
            x,ins,y=batches[step-1]
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss=ce(net(x,ins),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            with torch.no_grad():
                for group in groups:group.watch()
                opt.step()
                for group in groups:group.fold()
            elapsed+=time.perf_counter()-start
            if groups and step%WINDOW==0:
                with torch.no_grad():
                    before=[p.clone() for p in net.parameters()]
                    logits=net(x[:3],ins[:3])
                    start=time.perf_counter()
                    for group in groups:group.refresh(seed,step<STEPS)
                    elapsed+=time.perf_counter()-start
                    after=net(x[:3],ins[:3])
                    assert all(torch.equal(p,q) for p,q in zip(before,net.parameters()))
                    assert torch.equal(logits,after)
                    checks.append(dict(seed=seed,arm=arm,step=step,committed=int(step<STEPS),error=float((logits-after).abs().max())))
        if monitor is not None:
            monitor(step,net)
        if step%16==0:
            d,dt,de=evaluate(net,dev);g,gt,ge=evaluate(net,gen)
            curve.append(dict(seed=seed,arm=arm,step=step,dev=d,gen=g,dev_tok=dt,gen_tok=gt,
                              dev_exact=de,gen_exact=ge,seconds=elapsed))
    return curve,checks,[r for ch in groups for r in ch.records]

def main():
    rng=np.random.default_rng(312072)
    dev=pack('dev',rng,192);gen=pack('gen',rng,192)
    allrows=[];allchecks=[];allgraphs=[]
    # Exclude one-time pytorch optimizer startup from update times.
    warm=m.Model().eval()
    torch.optim.AdamW(warm.parameters())
    for seed in range(3081,3089):
        data=pack('train',np.random.default_rng(seed+780),STEPS*16)
        batches=list(zip(*(t.split(16) for t in data)))
        for arm in np.random.default_rng(seed+8822).permutation(ARMS):
            curve,checks,graphs=run(seed,arm,batches,dev,gen)
            print(seed,arm,round(curve[-1]['gen'],4),round(curve[-1]['seconds'],2),flush=True)
            allrows+=curve;allchecks+=checks;allgraphs+=graphs
            for name,records in [('curves',allrows),('checks',allchecks),('graphs',allgraphs)]:save(name,records)
if __name__=='__main__':main()

