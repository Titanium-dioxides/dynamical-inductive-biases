"""Parameter-free, training-only reallocation of a proposed AdamW step.
The caller supplies the FFN hidden activations before the down projection.
No topic IDs, replay buffer, gradients from other batches or inference state.
"""
import torch

class PathInertia:
    def __init__(self,pairs,mode='multi',strength=.35):
        self.pairs=list(pairs)
        self.mode=mode
        assert mode in ('multi','fast','medium','shuffle','reverse','flat','zero')
        self.strength=strength
        up,down=self.pairs[0]
        assert all(u.shape==up.shape and d.shape==down.shape==up.T.shape for u,d in self.pairs)
        self.trace=torch.zeros(3,len(self.pairs),len(up),device=up.device)
        self.rate=torch.tensor([.25,1/16,1/96],device=up.device)[:,None,None]
    @torch.no_grad()
    def before(self,acts):
        # No corresponding model weights or activations are kept between batches.
        self.old=[(u.detach().clone(),v.detach().clone()) for u,v in self.pairs]
        power=torch.stack([a.detach().float().square().mean((0,1))*d.square().sum(0) for a,(_,d) in zip(acts,self.pairs)])
        x=(power+1.e-12).log()
        x=x-x.mean(-1,keepdim=True)
        f,m,r=self.trace.unbind()
        hist=f-r if self.mode=='fast' else m-r if self.mode=='medium' else (f+m)*.5-r
        now=x-r
        denom=lambda z:z.square().mean(-1,keepdim=True).clamp_min(1.e-8).sqrt()
        align=((hist*now).mean(-1,keepdim=True)/(denom(hist)*denom(now))).clamp(0,1)
        if self.mode=='flat':align=torch.ones_like(align)
        preference=(hist/denom(hist)).tanh()
        if self.mode=='shuffle':preference=preference.roll(139,-1)
        if self.mode=='reverse':preference=-preference
        gain=1+self.strength*align*preference
        self.trace.lerp_(x.unsqueeze(0).expand_as(self.trace),self.rate)
        return gain,align,x
    @torch.no_grad()
    def after(self,gain):
        # Normalize the two weight matrices jointly in each block.
        pre=[];post=[]
        for (up,down),(u,v),g in zip(self.pairs,self.old,gain):
            du=up-u;dv=down-v
            energy=du.square().sum(1)+dv.square().sum(0)
            scale=(energy.sum()/(energy*g.square()).sum().clamp_min(1.e-30)).sqrt()
            w=g*scale
            up.add_(du*(w[:,None]-1));down.add_(dv*(w[None,:]-1))
            pre.append(energy)
            post.append((up-u).square().sum(1)+(down-v).square().sum(0))
        self.old=None
        return torch.stack(pre),torch.stack(post)
