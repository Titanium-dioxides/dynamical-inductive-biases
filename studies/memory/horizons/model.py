"""Per-channel forward inertia. No retained attention tensors or nonlocal reader."""
import torch
import torch.nn.functional as F
from torch import nn
from stories import *
D=64
L=3
H=192
MODES=['plain','fast','mid','slow','equal','adaptive']
M=len(MODES)
RHOS=[.15,.65,.94]
def init(seed,device):
    rng=np.random.default_rng(13*seed+257)
    def w(i,j,k=1.):return rng.standard_normal((i,j),dtype=np.float32)*(k/np.sqrt(float(i)).item())
    p=[w(T,D,.6),w(V,D,2.),w(D,V)]
    for _ in range(L):
        p.extend([w(D,3*D),w(D,D,.6),w(D,H),w(H,D,.6)])
    return [nn.Parameter(torch.tensor(a,device=device)[None].repeat(M,1,1)) for a in p]
def layers(logits,fixed=None):
    # The amplitude is identical in every active condition.
    m=fixed if fixed is not None else logits.new_tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1/3,1/3,1/3]])
    return torch.cat((m[:,None].expand(-1,L,-1),logits.softmax(-1)[None]),0)
def kernel(device):
    time=torch.arange(S,device=device)
    lag=time[:,None]-time[None,:]-1
    rho=torch.tensor(RHOS,device=device)[:,None,None]
    return (lag>=0).float()*(1-rho)*rho.pow(lag.clamp_min(0))

def block(p,i,h):
    # Shape [model, independent sentence, token, width].
    m,b,t,d=h.shape
    qkv,o,u,v=p[3+4*i:7+4*i]
    z=F.layer_norm(h,(D,))
    q,k,x=torch.bmm(z.reshape(m,b*t,D),qkv).reshape(m*b,t,3,2,D//2).permute(2,0,3,1,4).unbind()
    z=F.scaled_dot_product_attention(q,k,x,is_causal=True)
    h=h+torch.bmm(z.transpose(1,2).reshape(m,b*t,D),o).reshape(m,b,t,D)
    pre=F.layer_norm(h,(D,)).reshape(m,b*t,D)
    return h,F.gelu(torch.bmm(pre,u)).float().reshape(m,b,t,H),v
def activity(a):
    x=a.relu().mean(-2)
    return F.layer_norm(x,(H,)).tanh()
def tokens(p,x):
    m,b,t=x.shape
    with torch.autocast('cuda',enabled=False):
        word=torch.eye(V,device=x.device)[x.reshape(m,b*t)]
        return torch.bmm(word,p[1]).reshape(m,b,t,D)+p[0][:,None,:t]
def residual(h,a,v,fac):
    m,b,t,_=h.shape
    return h+torch.bmm((a*(1.+.95*fac.unsqueeze(-2))).reshape(m,b*t,H),v).reshape(m,b,t,D)
def decode(p,h):
    m,b,t,d=h.shape
    return torch.bmm(F.layer_norm(h,(D,)).reshape(m,b*t,D),p[2]).reshape(m,b,t,V)

def train_forward(p,x,weights,filt):
    # Exact unrolling by a strictly causal temporal convolution at each layer.
    m,b,s,t=x.shape
    h=tokens(p,x.reshape(m,b*s,t))
    patterns=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        q=activity(a).reshape(m,b,s,H)
        patterns.append(q.detach())
        coeff=(weights[:,l,:,None,None]*filt[None]).sum(1)
        trace=torch.bmm(coeff,q.transpose(1,2).reshape(m,s,b*H))
        trace=trace.reshape(m,s,b,H).transpose(1,2).reshape(m,b*s,H)
        h=residual(h,a,v,trace)
    return decode(p,h).reshape(m,b,s,t,V),patterns

@torch.no_grad()
def advance(p,x,weights,state=None,read=False,observe=False):
    # This is the only function used for individual event inputs at test time.
    m,b,t=x.shape
    h=tokens(p,x)
    rho=h.new_tensor(RHOS)[None,None,:,None]
    nxt=[];acts=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        old=state[l] if state is not None else h.new_zeros(m,b,3,H)
        fac=(old*weights[:,l,None,:,None]).sum(-2)
        if observe:acts.append((a[:,:,-1].relu()*(1+.95*fac)).clone())
        if not read:nxt.append(rho*old+(1-rho)*activity(a)[:,:,None])
        h=residual(h,a,v,fac)
    if read:
        z=decode(p,h)[:,:,-1]
        return (z,torch.stack(acts)) if observe else z
    return torch.stack(nxt)
