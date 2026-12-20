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
            if i+1 in (512,2048,4096,TOTAL):
                print("step",i+1,round(time.time()-start,1),log[i-255:i+1,1].mean(0).view(-1,3,2).mean(0).cpu().numpy(),flush=True)
        assert torch.isfinite(log).all()
        np.savez_compressed(root/'orbit_trace.npz',trace=log.cpu().numpy())
        np.savez(root/'orbit_net.npz',**{f'w{i}':v.detach().cpu().numpy() for i,v in enumerate(p)})
        evaluate(p,w)
@torch.no_grad()
def evaluate(p,w):
    n=512
    raw=dataset(n,160,961300).long().repeat_interleave(3,0)
    y=raw[:,:,:,4:]
    out=dict(target=y.cpu().numpy().astype(np.int8))
    for key,theta in [('base',ANGLE),('all',ANGLE),('shuffle',ANGLE)]:
        state=None;pred=[];ticks=[]
        for i in range(160):
            query=raw[:,:,i,:3]
            z=advance(p,query,w,state,read=True)[:,:,:32].reshape(M,n,2,16)
            pred.append(z.argmax(-1))
            state=advance(p,raw[:,:,i,:4],w,state,theta=theta,override=key,ticks=ticks)
        pred=torch.stack(pred,2)
        if key=='base':
            g=torch.stack(ticks).reshape(160,L,M,n,6).permute(2,1,3,0,4)
            bit=raw[:,None,:,:,3,None]-23
            out['ticks']=torch.stack([((g*(bit==v)).sum((2,3))/(bit==v).sum((2,3))) for v in [0,1]],-1).cpu().numpy()
            out['bits']=raw[1::3,:,:,3].cpu().numpy()-23
            ref=train_forward(p,raw[:,:4,:N,:4],w,kernel(device))[0][:,:,:,2,:32].reshape(M,4,N,2,16).argmax(-1)
            print('online agreement',float((ref==pred[:,:4,:N]).float().mean()))
            assert float((ref==pred[:,:4,:N]).float().mean())>.999
        out[key]=pred.cpu().numpy().astype(np.int8)
        for a,b in [(16,48),(48,96),(96,160)]:
            print(key,a,b,((pred==y)[:,:,a:b].float().mean((1,2)).view(-1,3,2).mean(0)).cpu().numpy(),flush=True)
    np.savez_compressed(root/'orbit_eval.npz',**out)
if __name__=='__main__':train()
