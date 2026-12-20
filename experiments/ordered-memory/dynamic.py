from base import *
from cooperation import contrast
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
ARMS=('A','E','S','R','P','Z','F')
GAIN=.35
SPARSE=3
K=8 # per action, eight of 384 slow cooperation coordinates in one layer
def mix(logits,arms,alpha):
    eq=logits.new_full((L,3),1/3)
    a=logits.softmax(-1)
    single=torch.zeros_like(eq)
    single[:,1]=1.
    tables={'A':a,'E':eq,'S':single,
            'R':a.detach().flip(0),'P':a.detach(),'Z':eq*0,'F':eq,'shared':eq}
    return eq+alpha*(torch.stack([tables[k] for k in arms])-eq)
def operators(device):
    t=torch.arange(S,device=device)
    lag=t[:,None]-t[None,:]-1
    rho=torch.tensor(RATES,device=device)[:,None,None]
    base=(lag>=0).float()*(1-rho)*rho.pow(lag.clamp_min(0))
    angle=lag*(math.pi/8)
    corr=torch.stack((angle.cos()-1,angle.sin(),lag/16,(lag%2).float()))*base[2]/3
    return base,corr,lag
def shuffle(lag,b):
    # Random ranks only for strict predecessors. Keep future indices at the end.
    noise=torch.rand(b,S,S,device=lag.device)
    rank=torch.where(lag>=0,noise,2.-lag.float()).argsort(-1)
    return rank
def sparse_delta(q,corr):
    # (time,batch,24) -> transpose-free temporal corrections per two coordinates.
    t,b,_=q.shape
    r,h,f=[x.reshape(t,-1) for x in q.split(K,-1)]
    turn=torch.stack((-r[:,1::2],r[:,::2]),-1).flatten(-2)
    dr=corr[0]@r+corr[1]@turn
    d=corr[2]@h[:,1::2]
    dh=torch.stack((d,d*0),-1).flatten(-2)
    d=corr[3]@(f[:,1::2]-f[:,::2])
    df=torch.stack((d,-d),-1).flatten(-2)
    return torch.cat([x.reshape(t,b,K) for x in (dr,dh,df)],-1).float()
def transition(x,enabled=(1,1,1)):
    parts=[]
    for i,v in enumerate(x.split(K,-1)):
        a,b=v[...,::2],v[...,1::2]
        if enabled[i]:
            if i==0:
                c=math.cos(math.pi/8);s=math.sin(math.pi/8)
                a,b=c*a-s*b,s*a+c*b
            elif i==1:a=a+b/16
            else:a,b=b,a
        parts.append(torch.stack((a,b),-1).flatten(-2))
    return torch.cat(parts,-1)
def gate(a,trace):
    unary,edge=trace.clamp(-1,1).chunk(2,-1)
    g=(GAIN/2)*(unary.unsqueeze(-2)+contrast(a).roll(1,-1)*edge.unsqueeze(-2))
    return a*(1+torch.stack((g,-g),-1).flatten(-2)),g
def add(h,a,v,fac):
    m,n,t,d=h.shape
    gated,g=gate(a,fac)
    return h+torch.bmm(gated.reshape(m,n*t,H),v).reshape(m,n,t,D),g
def forward(p,x,w,kernels,alpha,custom,measure=False,cut=False,perm=None,locate=False):
    m,b,s,t=x.shape
    h=tokens(p,x.reshape(m,b*s,t))
    base,corr,lag=kernels[:3]
    pats=[];stats=[]
    if custom and perm is None:perm=shuffle(lag,b)
    for l in range(L):
        h,a,v=block(p,l,h)
        q=activity(a).reshape(m,b,s,H)
        pats.append(q[0].detach())
        if cut:q=q.detach()
        coeff=(w[:,l,:,None,None]*base).sum(1)
        xq=q.transpose(1,2).contiguous()
        tr=torch.bmm(coeff,xq.reshape(m,s,-1)).reshape(m,s,b,H).float()
        if custom:
            # Reorder A's age weights, then linearly fade that map to E.
            cp=coeff[4].expand(b,-1,-1)
            # cp already contains alpha. Fade the permuted term via A's pre-fade
            # coefficients supplied in kernels during transition, not twice.
            pure=cp if len(kernels)==3 else kernels[3][l].expand(b,-1,-1)
            diff=pure.gather(2,perm)-pure
            delta=torch.bmm(diff,q[4]).transpose(0,1).float()
            tr[4]=tr[4]+alpha*delta
            if l==SPARSE:
                sl=slice(H//2,H//2+3*K)
                tr[6,:,:,sl]=tr[6,:,:,sl]+alpha*sparse_delta(xq[6,:,:,sl],corr)
        fac=tr.transpose(1,2).reshape(m,b*s,H)
        if locate:
            gated,g=gate(a,fac)
            stats.append((a[:,:,3],gated[:,:,3],v))
            h=h+torch.bmm(gated.reshape(m,b*s*t,H),v).reshape(m,b*s,t,D)
        else:
            h,g=add(h,a,v,fac)
            if measure:stats.append(g[:,::53,2,::17].detach().reshape(m,-1))
    return decode(p,h).reshape(m,b,s,t,V),pats,stats
@torch.no_grad()
def online(p,x,w,state=None,read=False,sparse=None,enabled=(1,1,1)):
    # Native P is intentionally not evaluated with extra history. P joins
    # every frozen common-dynamics evaluation including both primary endpoints.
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
            if sparse is not None and l==SPARSE:
                sl=slice(H//2,H//2+3*K)
                r=old[sparse,:,2,sl]
                y[sparse,:,2,sl]+=.94*(transition(r,enabled)-r)
            nxt.append(y)
        h,_=add(h,a,v,z)
    if read:return decode(p,h)[:,:,-1]
    return torch.stack(nxt),decode(p,h)
