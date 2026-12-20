"""Controlled experiment. State reads modulate layer 1 FFN pairs. One step per event."""
from blocks import *
from pathlib import Path
import sys,time
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
assert D==64
RULES=('ema','shear','rotate','reflect','oblique','frozen')
TASKS=('more','parity','mod4','order')
PART=int(os.environ.get('PART','0'))
SEEDS=tuple(range(92601+PART*3,92604+PART*3))
M=C*len(SEEDS)
P=H//4
N=32
BS=12
STEPS=4096
root=Path('runs')/str(PART)
def initialize(device):
    params=[init(s,device) for s in SEEDS]
    return [nn.Parameter(torch.cat(list(z))) for z in zip(*params)]
def base_tokens(device):
    return torch.tensor([[0,1,17,23+k] for k in range(3)],device=device).expand(M,-1,-1).contiguous()
def front(p,events):
    h,a,v=block(p,0,tokens(p,events))
    # Two straight-through binary decisions per pair from the last input position.
    x=a[:,:,3,::2]-a[:,:,3,1::2]
    g=torch.sigmoid(3*x)
    g=((x>0).float()+(g-g.detach())).reshape(len(SEEDS),C,3,P,2)
    return h[:,0,:3],a[:,0,:3],v,g
def getg(g,initial):
    return torch.cat([g[:,:5],initial[:,5:]],1)
def table(g,perp=False):
    # Axis pair control reflects x then y. Oblique reflects x then swaps x and y.
    # A homogeneous third column handles EMA translations without modifying other arms.
    a,b=g.unbind(-1)
    one=torch.ones_like(a);zero=torch.zeros_like(a)
    x=1-2*a;y=1-2*b
    diag=(x,y,zero,zero)
    swap=((1-b)*x,1-b,b,b*x)
    turn=((1-a)*y,(1-a)*y,-a*y,a*y)
    shear=(one,one,(a-b)*.125,zero)
    ema=(one*.94,one*.94,zero,zero)
    forms=(ema,shear,turn,diag,diag if perp else swap,diag if perp else swap)
    select=lambda k:torch.stack([op[k][:,i] for i,op in enumerate(forms)],1).flatten(0,1)
    A=torch.stack([select(i) for i in [0,2,3,1]],-1).view(M,3,P,2,2)
    shift=torch.stack([torch.stack([-x[:,0],-y[:,0]],-1)*.06]+[g[:,j]*0 for j in range(1,C)],1).flatten(0,1)
    return A,shift
def init_state(ref):
    return ref.new_tensor([.625,.25]).expand(M,P,2)
def lookup(A,x):
    return A[torch.arange(M,device=x.device).view(M,*([1]*(x.ndim-1))),x]
def read(p,h,a,v,z):
    # Every query uses the same within-utterance hidden prefix. Never see next event.
    b=z.shape[1]
    signed=z.flatten(-2).clamp(-1,1)
    fac=torch.stack((signed,-signed),-1).flatten(-2)
    act=a[:,None]*(1+.95*fac[:,:,None])
    h=h[:,None]+torch.bmm(act.reshape(M,b*3,H),v).reshape(M,b,3,D)
    for l in [1,2]:
        h,f,v=block(p,l,h)
        h=h+torch.bmm(f.reshape(M,b*3,H),v).reshape(M,b,3,D)
    return decode(p,h)[:,:,-1,:10].float()
def predict(p,ev,g0,x):
    h,a,v,g=front(p,ev)
    g=getg(g,g0)
    A,shift=table(g)
    # Flatten scene into groups for scan.
    B=x.shape[1]
    AA=A.repeat_interleave(B,0)
    bb=shift.repeat_interleave(B,0)
    ii=torch.arange(M*B,device=x.device)[:,None]
    seq=x.reshape(M*B,-1)
    a1=AA[ii,seq]; b1=bb[ii,seq].unsqueeze(-1)
    d=1
    while d<seq.shape[1]:
        right=a1[:,d:]
        b1=torch.cat((b1[:,:d],right@b1[:,:-d]+b1[:,d:]),1)
        a1=torch.cat((a1[:,:d],right@a1[:,:-d]),1)
        d*=2
    z=a1[...,0]*.625+a1[...,1]*.25+b1.squeeze(-1)
    z=z.reshape(M,-1,P,2)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=z.is_cuda):
        scores=read(p,h,a,v,z)
    return scores.reshape(M,B,-1,10),z,g
def truths(x):
    a=(x==0).astype('int64').cumsum(-1)
    b=(x==1)
    return np.stack([a>b.cumsum(-1),a%2,a%4,((a*b).cumsum(-1))%2],axis=-1).astype('int64')
def decisions(z):
    return torch.stack([p.argmax(-1) for p in z.split([2,2,4,2],-1)],-1)
def generate(seed,nsteps):
    x=np.random.default_rng(seed+73171).integers(0,3,(nsteps,BS,N),dtype=np.int16)
    return np.concatenate((x[...,None],truths(x)),axis=-1).astype('int16')
def capture(f):
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):f()
    torch.cuda.current_stream().wait_stream(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):rec=f()
    return graph,rec
def train(steps):
    root.mkdir(parents=True,exist_ok=True)
    dev='cuda';t0=time.time()
    data=torch.tensor(np.stack([generate(seed,steps) for seed in SEEDS],1),device=dev)
    buffer=torch.zeros(len(SEEDS),BS,N,5,dtype=torch.long,device=dev)
    p=initialize(dev);ev=base_tokens(dev)
    with torch.no_grad():g0=front(p,ev)[-1].clone()
    opt=torch.optim.AdamW(p,lr=.001,betas=(.9,.97),weight_decay=.01,fused=True,capturable=True)
    def step():
        opt.zero_grad(set_to_none=True)
        batch=buffer.repeat_interleave(C,0)
        z,state,g=predict(p,ev,g0,batch[...,0])
        targets=batch[...,1:]
        losses=torch.stack([F.cross_entropy(q.reshape(-1,q.size(-1)),targets[...,j].reshape(-1),reduction='none').reshape(M,-1).mean(1) for j,q in enumerate(z.split([2,2,4,2],-1))],1)
        losses.mean(1).sum().backward()
        with torch.no_grad():
            gradnorm=torch.stack([v.grad.flatten(1).square().sum(1) for v in p]).sum(0).sqrt()
            for v in p:v.grad.mul_((1./gradnorm.clamp_min(1.)).view(M,1,1))
            opt.step()
            hit=(decisions(z)==targets).float().mean((1,2))
            changes=(g!=g0).float().flatten(2).mean(-1).flatten()
            return torch.cat((losses.detach(),hit,gradnorm[:,None],changes[:,None],(state.abs()>1).float().flatten(1).mean(1)[:,None]),1)
    graph,rec=capture(step)
    with torch.no_grad():
        for v,a in zip(p,initialize(dev)):v.copy_(a)
        for st in opt.state.values():
            for v in st.values():v.zero_()
        history=torch.empty(steps,M,11,device=dev)
        for i in range(steps):
            buffer.copy_(data[i]);graph.replay();history[i].copy_(rec)
            if i+1 in [128,512,1024,2048,4096,steps]:
                print('step',PART,i+1,round(time.time()-t0,1),'MB',torch.cuda.max_memory_allocated()//2**20,history[max(0,i-127):i+1,:,4:8].mean(0).view(-1,C,4).mean(0).cpu().numpy().round(3),flush=True)
                assert torch.isfinite(history[:i+1]).all()
                if i+1 in [512,2048,steps]:
                    temp=root/'working.npz'
                    np.savez(temp,initial=g0.cpu().numpy(),**{f'w{k}':v.cpu().numpy() for k,v in enumerate(p)})
                    temp.replace(root/f'net_{i+1}.npz')
        np.savez_compressed(root/'history.npz',log=history.cpu().numpy())
        print('complete',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:root=Path('smoke')/str(PART)
    train(int(sys.argv[1]) if len(sys.argv)>1 else STEPS)
