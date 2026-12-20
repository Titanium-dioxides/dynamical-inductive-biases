"""Packed self-attention and a training-only, local update bias. PyTorch only."""
import torch
from torch import nn
from torch.nn import functional as F
try:
    from .rule import tile_graph,redirect
except ImportError:
    from rule import tile_graph,redirect

# Exported mean absolute sharp response x .90 from the COGS encoder.
DONOR_ALPHA=0.6476257503032684


class PackedAttention(nn.Module):
    """Self attention. Replace the block before constructing an optimizer."""
    def __init__(self,original):
        super().__init__()
        self.heads=original.heads
        layers=(original.q,original.k,original.v)
        d=original.q.in_features
        self.qkv=nn.Linear(d,3*d,device=original.q.weight.device,dtype=original.q.weight.dtype)
        with torch.no_grad():
            self.qkv.weight.copy_(torch.cat([p.weight for p in layers]))
            self.qkv.bias.copy_(torch.cat([p.bias for p in layers]))
        self.o=original.o
        self.train(original.training)

    def forward(self,x,memory,mask=None,causal=False):
        if x is not memory:
            raise ValueError('Use the original attention for cross-attention')
        b,s,d=x.shape
        q,k,v=self.qkv(x).view(b,s,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        h=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal)
        return self.o(h.transpose(1,2).reshape(b,s,d))


def pack_blocks(blocks):
    for block in blocks:
        block.selfatt=PackedAttention(block.selfatt)


def unpack_state(model):
    """Export ordinary split Q, K and V entries for inference with the old model."""
    state={}
    for name,value in model.state_dict().items():
        if '.qkv.' in name:
            for key,t in zip(('q','k','v'),value.chunk(3)):
                state[name.replace('.qkv.',f'.{key}.')]=t.contiguous()
        else:
            state[name]=value
    return state


class LocalStep:
    """After backward + clipping, call step in place of opt.step. Single FP32 AdamW group."""
    def __init__(self,blocks,alpha=DONOR_ALPHA):
        self.alpha=alpha
        self.t=0
        self.r=None
        self.ws=[]
        for b in blocks:
            self.ws.extend([(b.selfatt.qkv.weight,False),(b.selfatt.o.weight,True),
                            (b.ff[1].weight,False),(b.ff[4].weight,True)])
        self.d=self.ws[0][0].size(1)
        self.sizes=[p.size(1 if tr else 0) for p,tr in self.ws]
        if not abs(alpha)<1 or any(size%16 for size in self.sizes):
            raise ValueError('Channels must be multiples of 16, absolute gain < 1')
        if any(p.size(0 if tr else 1)!=self.d or p.dtype!=torch.float32 for p,tr in self.ws):
            raise ValueError('Expected uniform FP32 widths')

    def stack(self,opt=None):
        pieces=[]
        for p,tr in self.ws:
            z=p if opt is None else opt.state[p]['exp_avg']
            pieces.append(z.T if tr else z)
        return torch.cat(pieces).view(-1,16,self.d)

    def extra_bytes(self):
        return 0 if self.r is None else self.r.numel()*self.r.element_size()

    def state_dict(self):
        return dict(t=self.t,alpha=self.alpha,r=self.r)

    def load_state_dict(self,state):
        self.t=state['t']
        self.alpha=state['alpha']
        self.r=state['r']

    @torch.no_grad()
    def step(self,opt):
        if not isinstance(opt,torch.optim.AdamW) or len(opt.param_groups)!=1:
            raise TypeError('One AdamW group required')
        if self.t and self.t%8==0:
            self.r=tile_graph(self.stack(opt),self.alpha)
        self.t+=1
        if self.t<10 or self.t%2==1:
            opt.step()
            return
        pg=opt.param_groups[0]
        anchor=self.stack().mul_(1-pg['lr']*pg['weight_decay'])
        opt.step()
        moved=redirect(anchor-self.stack(),self.r)
        new=anchor.sub_(moved).view(-1,self.d)
        for (p,tr),w in zip(self.ws,new.split(self.sizes)):
            p.copy_(w.T if tr else w)
