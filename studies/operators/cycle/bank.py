"""Exploratory non-dissipative update on slow edges. Local activity defines the center."""
from model import *
from pathlib import Path
from cooperation import contrast
RULES=('orbit','learn','bank')
PART=int(os.getenv('PART','0'))
SEEDS=tuple(range(91401+PART*3,91404+PART*3))
def initall(device):
    groups=[init(seed,device) for seed in SEEDS]
    return [nn.Parameter(torch.cat([g[k] for g in groups])) for k in range(len(groups[0]))]
def rotate(u,phi):
    return phi.cos()*u+phi.sin()*turn(u)
def spin(a,x,theta,override=None):
    # Half the edges advance by a fixed angle, half can step conditionally.
    # Evaluate on the last input position. Never expose a query's future.
    z=a[...,-1,:12:2]-a[...,-1,1:12:2]
    g=(3*z).sigmoid()
    tick=torch.cat((torch.ones_like(g[0::3]).unsqueeze(1),
                    g[1::3,...,:1].expand_as(g[1::3]).unsqueeze(1),
                    g[2::3].unsqueeze(1)),1).flatten(0,1)
    if override=='all':tick[:]=1.
    if override=='shuffle':tick=tick.roll(1,1)
    return theta*torch.cat((torch.ones_like(tick),tick),-1)[...,None]
def train_forward(p,x,w,filt):
    m,b,s,t=x.shape
    h=tokens(p,x.reshape(m,b*s,t))
    base=filt[0]
    for l in range(L):
        h,a,v=block(p,l,h)
        q=activity(a).view(m,b,s,H)
        mix=(w[:,l,:,None,None]*base[None]).sum(1)
        qq=q.transpose(1,2).reshape(m,s,b*H)
        with torch.autocast('cuda',enabled=False):
            phase=spin(a.reshape(m,b,s,t,H),x,ANGLE)
            center=.5*q[...,H//2:].reshape(m,b,s,12,-1)
            # S_t=R(phi_t) S_(t-1)+(I-R(phi_t)) c_t. Move into rotating coordinates.
            total=phase.cumsum(2)
            before=F.pad(total[:,:,:-1],(0,0,0,0,1,0))
            add=rotate(center,-total)-rotate(center,-before)
            prior=F.pad(add[:,:,:-1].cumsum(2),(0,0,0,0,1,0))
            r=rotate(prior,before).reshape(m,b,s,H//2)
            trace=torch.bmm(mix,qq).reshape(m,s,b,H).transpose(1,2)
            usual=torch.matmul(base[2],qq).view(m,s,b,H).transpose(1,2)[...,H//2:]
            delta=w[:,l,2,None,None,None]*(r-usual)
            fac=torch.cat([trace[...,:H//2],trace[...,H//2:]+delta],-1)
        h=residual(h,a,v,fac.reshape(m,b*s,H))
    return decode(p,h).reshape(m,b,s,t,V),None

@torch.no_grad()
def advance(p,x,weights,state=None,read=False,theta=ANGLE,override=None,ticks=None):
    m,b,t=x.shape
    h=tokens(p,x)
    rho=h.new_tensor(RHOS)[None,None,:,None]
    nxt=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        old=state[l] if state is not None else h.new_zeros(m,b,3,H)
        fac=(old*weights[:,l,None,:,None]).sum(-2)
        if not read:
            q=activity(a)
            y=rho*old+(1-rho)*q[:,:,None]
            c=.5*q[...,H//2:].reshape(m,b,12,-1)
            r=old[:,:,2,H//2:].reshape_as(c)
            phi=spin(a,x,theta,override)
            if ticks is not None:ticks.append(phi[:,:,6:,0]/ANGLE)
            y[:,:,2,H//2:]=(c+rotate(r-c,phi)).flatten(-2)
            nxt.append(y)
        h=residual(h,a,v,fac)
    if read:return decode(p,h)[:,:,-1]
    return torch.stack(nxt)
