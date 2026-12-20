"""Standalone packed pre-norm encoder. Only requires torch, packed.py and rule.py."""
import torch
from torch import nn
from torch.nn import functional as F
try:
    from .packed import LocalStep
except ImportError:
    from packed import LocalStep


class SelfAttention(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.qkv=nn.Linear(d,3*d)
        self.o=nn.Linear(d,d)

    def forward(self,h,mask):
        n,t,d=h.shape
        q,k,v=self.qkv(h).reshape(n,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind()
        out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        return self.o(out.transpose(1,2).reshape(n,t,d))


class CompactEncoderLayer(nn.Module):
    """Matches packed benchmark state keys and computation with dropout disabled."""
    def __init__(self,width=48,heads=4,hidden=None):
        super().__init__()
        if hidden is None:
            hidden=2*width
        if width%16 or width%heads or hidden%16:
            raise ValueError("width must divide into heads and both widths must be multiples of 16")
        self.selfatt=SelfAttention(width,heads)
        self.pre=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,hidden),
                              nn.GELU(),nn.Identity(),nn.Linear(hidden,width))

    def forward(self,x,mask=None):
        x=x+self.selfatt(self.pre(x),mask)
        return x+self.ff(x)


if __name__=='__main__':
    torch.manual_seed(13)
    torch.set_num_threads(1)
    model=nn.Sequential(CompactEncoderLayer(),CompactEncoderLayer())
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,betas=(.9,.98),foreach=True)
    rule=LocalStep(model)
    for t in range(20):
        x=torch.randn(32,8,48)
        opt.zero_grad(set_to_none=True)
        loss=F.mse_loss(model(x),x.tanh())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        rule.step(opt)
    print('Training smoke test:',t+1,'steps,',rule.extra_bytes(),'bytes of cached relations')
