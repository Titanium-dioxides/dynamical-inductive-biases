"""Local inertia on a directed ring of FFN channel pairs.

Inputs a have shape [..., token, channel], including no padding.
State has shape [..., scale, channel]. One event per call, no KV cache.
The read path is pointwise in tokens. The write path sees a complete event.
"""
import torch
import torch.nn.functional as F

RATES=(.15,.65,.94)
MODES=('node','pair','marginal','linked')

def contrast(a):
    """Local signed preference; no nonzero floor on a silent pair."""
    p=a.float().unflatten(-1,(-1,2))
    return (p[...,0]-p[...,1]).tanh()

def evidence(a,mode):
    """Record source at i, receiver at i+1, averaged over adjacent positions."""
    if mode=='node':
        r=a.float().relu().mean(-2)
        return F.layer_norm(r,(a.size(-1),)).tanh()
    z=contrast(a)
    unary=z.mean(-2)
    if mode=='pair' or a.size(-2)==1:
        edge=torch.zeros_like(unary)
    else:
        x=z[...,:-1,:].roll(1,-1)
        y=z[...,1:,:]
        if mode=='linked':
            edge=(x*y).mean(-2)
        elif mode=='marginal':
            # Exact expectation under independent uniform permutation
            # of the destination positions within this event.
            edge=x.mean(-2)*y.mean(-2)
        else:
            raise ValueError(mode)
    return torch.cat([unary,edge],-1)

def modulate(a,trace,mode,edge_fraction=.5):
    """trace is a mixture of *previous* states, shape [..., channel]."""
    if mode=='node':
        return a*(1+.95*trace.unsqueeze(-2))
    unary,edge=trace.chunk(2,-1)
    if mode=='pair':
        g=unary.unsqueeze(-2)
    else:
        g=(1-edge_fraction)*unary.unsqueeze(-2)+edge_fraction*contrast(a).roll(1,-1)*edge.unsqueeze(-2)
    signed=torch.stack((g,-g),-1).flatten(-2)
    return a*(1+.95*signed)

class LocalInertia(torch.nn.Module):
    """Stateless wrapper; caller owns a separate state per stream and layer."""
    def __init__(self,mode='linked',edge_fraction=.5):
        super().__init__()
        if mode not in MODES or not 0<=edge_fraction<=1:
            raise ValueError('invalid mode or fraction')
        self.mode=mode
        self.fraction=edge_fraction
        self.register_buffer('rho',torch.tensor(RATES)[:,None],persistent=False)

    def forward(self,a,state=None,mix=None,*,commit=True):
        if a.size(-1)%2 or not a.size(-2):
            raise ValueError('expected a nonempty sentence and an even channel count')
        shape=(*a.shape[:-2],len(RATES),a.size(-1))
        if state is None:
            state=a.new_zeros(shape,dtype=torch.float32)
        if state.shape!=shape:
            raise ValueError('incompatible stream, scale or channel dimensions')
        # mix is a normalized vector of length three, not logits.
        trace=state.mean(-2) if mix is None else (state*mix[...,None]).sum(-2)
        out=modulate(a,trace,self.mode,self.fraction)
        if not commit:
            return out,state
        q=evidence(a,self.mode)
        return out,self.rho*state+(1-self.rho)*q.unsqueeze(-2)
