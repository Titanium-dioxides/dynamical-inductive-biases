"""Auxiliary supervised clock and selective counter. No previous labels in the input."""
import model
from bank import *
from train import capture
from pathlib import Path
import time, sys
assert D==64
model.S=48
N=48
BATCH=8
TOTAL=8192
root=Path('runs')/f'rep{PART}';root.mkdir(exist_ok=True)
device='cuda'
def batch(seed,b,t):
    rng=np.random.default_rng(seed)
    # Random Bernoulli rate per stream. Conditional count at length n is uniform on 0..n.
    bit=(rng.uniform(size=(b,t))<rng.uniform(size=(b,1))).astype('int64')
    x=np.zeros((b,t,4),np.int16)
    x[:,:,1]=1;x[:,:,2]=17;x[:,:,3]=23+bit
    y=np.stack([np.broadcast_to(np.arange(t),(b,t)),bit.cumsum(1)-bit],-1)%16
    return np.concatenate([x,y.astype('int16')],2)
def dataset(b,t,offset):
    return torch.as_tensor(np.stack([batch(s+offset,b,t) for s in SEEDS]),device=device)
def train():
    start=time.time()
    diag=dataset(64,48,555551).long().repeat_interleave(3,0)
    tracks=[]
    data=dataset(BATCH*TOTAL,N,420011).view(len(SEEDS),TOTAL,BATCH,N,6)
    x=torch.zeros(len(SEEDS),BATCH,N,6,dtype=torch.long,device=device)
    p=initall(device)
    w=torch.ones((M,L,3),device=device)/3
    filt=kernel(device)
    opt=torch.optim.AdamW(p,lr=.0015,betas=(.9,.97),weight_decay=.01,capturable=True,fused=True)
    def step():
        opt.zero_grad(set_to_none=True)
        y=x.repeat_interleave(3,0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # The logit at token 3 can see previous events only, before the random bit.
            z=train_forward(p,y[:,:,:,:4],w,filt)[0][:,:,:,2,:32].reshape(M,BATCH,N,2,16)
            loss=F.cross_entropy(z.reshape(-1,16),y[:,:,:,4:].reshape(-1),reduction='none').reshape(M,BATCH,N,2)
            obj=loss.mean((1,2,3))
        obj.sum().backward()
        opt.step()
        return torch.stack([loss.detach().mean((1,2)),(z.argmax(-1)==y[:,:,:,4:]).float().mean((1,2))])
    graph,rec=capture(step)
    with torch.no_grad():
        for v,a in zip(p,initall(device)):v.copy_(a)
        for state in opt.state.values():
            for v in state.values():v.zero_()
        log=torch.zeros(TOTAL,2,M,2,device=device)
        for i in range(TOTAL):
            x.copy_(data[:,i]);graph.replay();log[i].copy_(rec)
            if (i+1)%256==0 or i==0:
                import bank
                fn=bank.spin
                gated=[]
                def watch(*args,**kwargs):
                    ans=fn(*args,**kwargs)
                    gated.append(ans[:,:,:,6:,0]/ANGLE)
                    return ans
                bank.spin=watch
                try:
                    scores=train_forward(p,diag[:,:,:,:4],w,filt)[0][:,:,:,2,:32].reshape(M,64,N,2,16)
                finally:bank.spin=fn
                bits=diag[:,:,:,3,None]-23
                g=torch.stack(gated,-1)
                diff=[]
                for val in [0,1]:
                    diff.append((g*(bits==val)[...,None]).sum((1,2))/(bits==val).sum((1,2))[...,None])
                hit=(scores.argmax(-1)==diag[:,:,:,4:])[:,:,16:].float().mean((1,2))
                sep=(diff[0]-diff[1]).abs().amax((1,2))
                tracks.append(torch.cat([hit,sep[:,None],torch.ones_like(sep[:,None])*(i+1)],1))
            if i+1 in (512,2048,4096,TOTAL):
                print("step",i+1,round(time.time()-start,1),log[i-255:i+1,1].mean(0).view(-1,3,2).mean(0).cpu().numpy(),flush=True)
        assert torch.isfinite(log).all()
        with np.load(root/'orbit_net.npz') as z:
            error=max(float(np.max(np.abs(z[f'w{j}']-x.cpu().numpy()))) for j,x in enumerate(p))
        np.savez(root/'tracking.npz',record=torch.stack(tracks).cpu().numpy(),maxerr=error)
        print("complete tracking",PART,error)
if __name__=='__main__':train()
