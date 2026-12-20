"""Trajectory kernels on the slow cooperation trace. No learned operator selector."""
from base import D,H,L,T,V,B,S,init,block,tokens,decode,activity,torch,nn,F,np,math
from cooperation import contrast
assert D==128 and H==384 and B==4
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
ARMS=('A','E','S','ROT','SHE','REF','MIX')
C=len(ARMS)
RATES=(.15,.65,.94)
GAIN=.35
def operators(device):
    t=torch.arange(S,device=device)
    lag=t[:,None]-t[None,:]-1
    rho=torch.tensor(RATES,device=device)[:,None,None]
    base=(lag>=0).float()*(1-rho)*rho.pow(lag.clamp_min(0))
    angle=lag*(math.pi/8)
    # Each temporal correction is added to ordinary slow EMA with mixing weight 1/3.
    corr=torch.stack((angle.cos()-1,angle.sin(),lag/16,(lag%2).float()))*base[2]/3
    return base,corr.contiguous()

def update(x,kind):
    a,b=x[...,::2],x[...,1::2]
    if kind=='ROT':
        c=math.cos(math.pi/8);s=math.sin(math.pi/8)
        a,b=c*a-s*b,s*a+c*b
    elif kind=='SHE': a=a+b/16
    elif kind=='REF': a,b=b,a
    else:raise ValueError(kind)
    return torch.stack((a,b),-1).flatten(-2)

def gate(a,trace):
    unary,edge=trace.clamp(-1,1).chunk(2,-1)
    g=(GAIN/2)*(unary.unsqueeze(-2)+contrast(a).roll(1,-1)*edge.unsqueeze(-2))
    return a*(1+torch.stack((g,-g),-1).flatten(-2)),g

def add(h,a,v,fac):
    m,n,t,d=h.shape
    gated,g=gate(a,fac)
    out=h+torch.bmm(gated.reshape(m,n*t,H),v).reshape(m,n,t,D)
    return out,g

def corrections(q,corr):
    # q is [model,time,batch,channel]. Only the last half are cooperative.
    n,t,b,h=q.shape
    v=q.reshape(-1,C,t,b,h)[:,3:,:,:,(h//2):]
    mix=v[:,3].chunk(3,-1)
    out=[]
    for k in range(3):
        part=torch.cat((v[:,k],mix[k]),-1).transpose(0,1).reshape(t,-1)
        if k==0:
            turn=torch.stack((-part[:,1::2],part[:,::2]),-1).flatten(-2)
            z=corr[0]@part+corr[1]@turn
        elif k==1:
            z=corr[2]@part[:,1::2]
            z=torch.stack((z,torch.zeros_like(z)),-1).flatten(-2)
        else:
            d=corr[3]@(part[:,1::2]-part[:,::2])
            z=torch.stack((d,-d),-1).flatten(-2)
        out.append(z.reshape(t,-1,b,h//2+h//6).transpose(0,1).float())
    comb=torch.cat([u[...,h//2:] for u in out],-1)
    return torch.stack([u[...,:h//2] for u in out]+[comb],1)

def forward(p,x,w,kernels,alpha,custom,measure=False,cut=False):
    m,b,s,t=x.shape
    h=tokens(p,x.reshape(m,b*s,t))
    base,corr=kernels
    pats=[];stats=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        q=activity(a).reshape(m,b,s,H)
        pats.append(q.detach())
        if cut:q=q.detach()
        coeff=(w[:,l,:,None,None]*base).sum(1)
        xq=q.transpose(1,2).contiguous()
        tr=torch.bmm(coeff,xq.reshape(m,s,-1)).reshape(m,s,b,H).float()
        if custom:
            d=corrections(xq,corr)*alpha
            tr=tr.reshape(-1,C,s,b,H)
            tr[:,3:,:,:,H//2:]=tr[:,3:,:,:,H//2:]+d
            tr=tr.reshape(m,s,b,H)
        h,g=add(h,a,v,tr.transpose(1,2).reshape(m,b*s,H))
        if measure:stats.append(g.detach())
    return decode(p,h).reshape(m,b,s,t,V),pats,stats

@torch.no_grad()
def online(p,x,w,alpha,state=None,read=False,custom=True):
    m,b,t=x.shape
    h=tokens(p,x)
    nxt=[]
    rho=h.new_tensor(RATES)[None,None,:,None]
    for l in range(L):
        h,a,v=block(p,l,h)
        old=state[l] if state is not None else h.new_zeros(m,b,3,H)
        z=(old*w[:,l,None,:,None]).sum(2)
        if not read:
            y=rho*old+(1-rho)*activity(a)[:,:,None]
            if custom:
                r=old[:,:,2,H//2:].reshape(-1,C,b,H//2)
                # During evaluation custom is used only at full strength.
                assert alpha==1.
                dst=y[:,:,2,H//2:].view(-1,C,b,H//2)
                for j,k in enumerate(ARMS[3:6]):
                    dst[:,3+j]+=.94*(update(r[:,3+j],k)-r[:,3+j])
                    src=r[:,6,:,64*j:64*(j+1)]
                    dst[:,6,:,64*j:64*(j+1)]+=.94*(update(src,k)-src)
            nxt.append(y)
        h,_=add(h,a,v,z)
    if read:return decode(p,h)[:,:,-1]
    return torch.stack(nxt),decode(p,h)
