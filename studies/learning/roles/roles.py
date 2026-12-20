"""Shared output coordinates. Changing the mixing matrix preserves the entire function."""
import torch,math
from torch import nn
from torch.nn import functional as F

class RoleBank(nn.Module):
    def __init__(self,n,width,gain=.5):
        super().__init__()
        self.gain=gain
        self.latent=nn.Parameter(torch.zeros(n,width,width))
        self.register_buffer('origin',torch.zeros_like(self.latent))
        self.register_buffer('carry',torch.zeros_like(self.latent))
        self.register_buffer('links',torch.eye(n))

    def matrices(self):
        with torch.autocast(self.latent.device.type,enabled=False):
            return self.carry+self.gain*(self.links@(self.latent-self.origin).flatten(1)).view_as(self.latent)

    @torch.no_grad()
    def retie(self,links):
        self.carry.copy_(self.matrices())
        self.origin.copy_(self.latent)
        self.links.copy_(links)

    @torch.no_grad()
    def fold_(self,blocks):
        for b,u in zip(blocks,self.matrices().reshape(len(blocks),2,*self.latent.shape[-2:])):
            for lin,k in zip((b.selfatt.o,b.ff[4]),u):
                w=torch.eye(len(k),device=k.device)+k
                lin.weight.copy_(w@lin.weight)
                if lin.bias is not None:lin.bias.copy_(w@lin.bias)

def stack(blocks,h,mask,bank=None):
    if bank is None:
        for b in blocks:h=b(h,mask)
        return h
    z=bank.matrices()
    for j,b in enumerate(blocks):
        a=b.selfatt(b.pre(h),mask)
        h=h+(a+F.linear(a,z[2*j]))
        f=b.ff(h)
        h=h+(f+F.linear(f,z[2*j+1]))
    return h

def interpolate_depth(c,n):
    # Same position on the normalized depth axis, never mix A and F in interpolation.
    import numpy as np
    depth=len(c)//2
    h=np.zeros((2*n,2*depth))
    for i,u in enumerate(np.linspace(0,depth-1,n)):
        for t in range(2):
            for j in range(depth):h[2*i+t,2*j+t]=max(0,1-abs(j-u))
    g=h@c@h.T
    d=np.sqrt(np.diag(g))
    return g/d[None,:]/d[:,None]

def links(c,power=.5):
    import numpy as np
    g=(np.eye(len(c))+c)*.5
    d,v=np.linalg.eigh((g+g.T)/2)
    assert d.min()>.49
    l=(v*(d**power))@v.T
    return l/np.linalg.norm(l,axis=1,keepdims=True)
