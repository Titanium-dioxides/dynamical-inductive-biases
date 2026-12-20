"""Prefer a path with consistent history, before observing the current batch.
No new optimizer state. Pass pairs of (up weight, down weight), both in FP32.
Call before_step on the same optimizer that will execute the proposed update,
then after(gain) before the next forward. Does not alter the AdamW moment tensors.
"""
from inertia import PathInertia
import torch
class Velocity(PathInertia):
    def __init__(self,pairs,mode='velocity',strength=.35):
        self.pairs=list(pairs)
        self.mode=mode
        self.strength=strength
        assert mode in ('velocity','shuffle','zero','reverse')
    @torch.no_grad()
    def before_step(self,opt):
        self.old=[(u.detach().clone(),v.detach().clone()) for u,v in self.pairs]
        speed=[]
        for u,v in self.pairs:
            if not opt.state.get(u):
                speed.append(torch.zeros(len(u),device=u.device))
                continue
            def terms(p,d):
                state=opt.state[p]
                return torch.stack((state['exp_avg'].square().sum(d),state['exp_avg_sq'].sum(d)))
            m,v2=(terms(u,1)+terms(v,0)).unbind()
            speed.append((m/v2.clamp_min(1.e-28)).sqrt())
        s=torch.stack(speed)
        pref=((s-s.mean(1,keepdim=True))*8.).tanh()
        if self.mode=='shuffle':pref=pref.roll(139,-1)
        if self.mode=='reverse':pref=-pref
        return 1+(0. if self.mode=='zero' else self.strength)*pref,s.mean(1,keepdim=True)
