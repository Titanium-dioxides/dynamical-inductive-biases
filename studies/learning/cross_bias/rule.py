"""Frozen COGS-to-encoder transfer and a small signed block preconditioner."""
from pathlib import Path
import torch
from torch.nn import functional as F

POLICY = Path(__file__).resolve().parents[1]/'learned_relations'/'policy.pt'


def encoder_response(source=POLICY):
    # Source groups store encoder projections before decoder projections.
    state=torch.load(source,map_location='cpu',weights_only=True)
    return [(state[f'banks.{k}.matrix']+state[f'banks.{k}.offsets']).tanh()[:n].contiguous()
            for k,n in enumerate((8,4))]


def strength(response):
    return .90*float(torch.cat([a[:,2:].abs().mean(dim=2) for a in response]).mean())


def dense_graph(gram,gain):
    c=gram.clone()
    c.diagonal(dim1=-2,dim2=-1).zero_()
    halves=torch.stack((c.relu(),(-c).relu()),dim=1)
    k=torch.cat((halves,halves.pow(8)),dim=1)
    d=k.sum(-1,keepdim=True).clamp_min(1.e-8).rsqrt()
    raw=(gain*(k*d*d.mT)).sum(1)
    sym=(raw+raw.mT)*.5
    s=sym.abs().sum(-1,keepdim=True).clamp_min(1.).rsqrt()
    return .90*(s*sym*s.mT)


def tile_graph(moment,alpha,tile=16):
    n,c,d=moment.shape
    a=F.normalize(moment.reshape(n*c//tile,tile,d),dim=-1)
    q=a@a.mT
    q.diagonal(dim1=-2,dim2=-1).zero_()
    q.pow_(3)
    inv=q.abs().sum(-1,keepdim=True).clamp_min(1.e-6).rsqrt()
    return q.mul_(inv).mul_(inv.mT).mul_(-alpha)


def redirect(u,r):
    x=u.reshape(r.shape[0],r.shape[1],u.shape[-1])
    v=torch.baddbmm(x,r,x).reshape_as(u)
    scale=u.norm(dim=(-2,-1),keepdim=True)/v.norm(dim=(-2,-1),keepdim=True).clamp_min(1.e-30)
    return v*scale


class FrozenUpdate:
    """Call step after backward and clipping, in place of AdamW.step.
    Expects two encoder blocks in source order. FP32, one AdamW group.
    """
    def __init__(self,blocks,mode,response=None,alpha=None):
        if mode not in ('transfer','tile'):
            raise ValueError(mode)
        self.mode=mode
        self.t=0
        self.params=[[],[]]
        for b in blocks:
            att=b.selfatt
            self.params[0].extend([(p.weight,p.columns) for p in (att.q,att.k,att.v,att.o)])
            self.params[1].extend([(p.weight,p.columns) for p in (b.ff[1],b.ff[4])])
        self.graph=[None,None]
        self.gains=[]
        self.gram=[]
        if mode=='transfer':
            if len(blocks)!=2:
                raise ValueError('Full source expects two encoder blocks')
            for group,z in zip(self.params,response if response is not None else encoder_response()):
                p=group[0][0]
                c=p.shape[0]
                gain=z if c==z.shape[2] else z.mean(dim=2,keepdim=True)
                self.gains.append(gain.to(p).clone())
                self.gram.append(p.new_zeros(len(group),c,c))
        else:
            self.alpha=alpha if alpha is not None else strength(
                response if response is not None else encoder_response())
            if not 0<=self.alpha<1 or any(g[0][0].shape[0]%16 for g in self.params):
                raise ValueError('Tile requires channels divisible by 16 and 0 <= alpha < 1')

    @staticmethod
    def stack(group,mode='weight',opt=None):
        def get(p):
            if mode=='weight':return p
            if mode=='grad':return p.grad
            return opt.state[p]['exp_avg']
        return torch.stack([get(p).T if transpose else get(p) for p,transpose in group])

    def extra_bytes(self):
        arrays=self.gains+self.gram+[v for v in self.graph if v is not None]
        return sum(v.numel()*v.element_size() for v in arrays)

    @torch.no_grad()
    def step(self,opt):
        if len(opt.param_groups)!=1 or not isinstance(opt,torch.optim.AdamW):
            raise TypeError('One AdamW parameter group required')
        pg=opt.param_groups[0]
        if self.t and self.t%8==0:
            for k,group in enumerate(self.params):
                if self.mode=='tile':
                    self.graph[k]=tile_graph(self.stack(group,'moment',opt),self.alpha)
                else:
                    self.graph[k]=dense_graph(self.gram[k]/8,self.gains[k])
                    self.gram[k].zero_()
        if self.mode=='transfer':
            for k,group in enumerate(self.params):
                g=F.normalize(self.stack(group,'grad'),dim=-1)
                self.gram[k].add_(g@g.mT)
        if self.t>=9:
            decay=1-pg['lr']*pg['weight_decay']
            anchors=[self.stack(g).mul_(decay) for g in self.params]
        opt.step()
        if self.t>=9:
            for group,r,a in zip(self.params,self.graph,anchors):
                u=a-self.stack(group)
                w=a-redirect(u,r)
                for (p,transpose),v in zip(group,w.unbind()):
                    p.copy_(v.T if transpose else v)
        self.t+=1
