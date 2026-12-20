"""No new persistent state. Accepts ordinary, dense, real-valued AdamW moments."""
from inertia import PathInertia
import torch

class MomentInertia(PathInertia):
    def __init__(self,pairs,mode='agree',strength=.35):
        self.pairs=list(pairs)
        self.mode=mode
        assert mode in ('agree','cosine','reverse','shuffle','zero')
        self.strength=strength
    @torch.no_grad()
    def before_step(self,opt):
        self.old=[(u.detach().clone(),v.detach().clone()) for u,v in self.pairs]
        direction=[]
        for up,down in self.pairs:
            if not opt.state.get(up):
                direction.append(torch.zeros(len(up),device=up.device))
                continue
            def evidence(p,dim):
                state=opt.state[p]
                a=p.grad;b=state['exp_avg']
                den=b.square() if self.mode=='cosine' else state['exp_avg_sq']
                return torch.stack([(a*b).sum(dim),a.square().sum(dim),den.sum(dim)])
            prod,gn,vn=(evidence(up,1)+evidence(down,0)).unbind()
            direction.append(prod/(gn*vn).clamp_min(1.e-35).sqrt())
        positive=torch.stack(direction).clamp_min(0.)
        support=(positive*5).tanh()
        pref=support
        if self.mode=='shuffle':pref=pref.roll(139,-1)
        if self.mode=='reverse':pref=-pref
        gain=1+(0. if self.mode=='zero' else self.strength)*pref
        return gain,support.mean(1,keepdim=True)
