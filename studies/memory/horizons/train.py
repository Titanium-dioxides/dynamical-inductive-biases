from model import *
import time,sys,hashlib,json
from pathlib import Path
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
WINDOW=256
def capture(f):
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):f()
    torch.cuda.current_stream().wait_stream(s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=f()
    return g,out

def train(seed,steps,out,ages):
    t0=time.monotonic()
    device='cuda'
    raw=corpus(seed,steps)
    data=torch.tensor(raw,device=device)
    x=torch.zeros(B,S,T+1,device=device,dtype=torch.long)
    p=init(seed,device)
    logits=nn.Parameter(torch.zeros(L,3,device=device))
    opt=torch.optim.AdamW(p,lr=.0015,betas=(.9,.97),weight_decay=.01,capturable=True,fused=True)
    filt=kernel(device)
    fixed=layers(logits)[:-1,0].detach()
    proj=torch.tensor(np.random.default_rng(189).choice([-1.,1.],(H,8)),device=device,dtype=torch.float32)
    def step():
        opt.zero_grad(set_to_none=True);logits.grad=None
        y=x[None].expand(M,-1,-1,-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            preds,patterns=train_forward(p,y[:,:,:,:T],layers(logits,fixed),filt)
            loss=F.cross_entropy(preds.reshape(-1,V),y[:,:,:,1:].reshape(-1),reduction='none').reshape(M,B,S,T)
            obj=loss.mean((1,2,3))
        obj.sum().backward()
        opt.step()
        with torch.no_grad():
            z=torch.stack([a[-1].reshape(B*S,H) for a in patterns])
            z=z-z.mean(1,keepdim=True)
            stat=z.transpose(1,2)@(z@proj)-z.square().sum(1).unsqueeze(-1)*proj
            hit=(preds[:,:,:,2].argmax(-1)==y[:,:,:,3]).float().mean((1,2))
            return torch.stack((obj.detach(),loss.detach()[:,:,:,2].mean((1,2)),hit)),stat,logits.grad
    graph,(stats,sketch,grad)=capture(step)
    with torch.no_grad():
        for v,a in zip(p,init(seed,device)):v.copy_(a)
        for state in opt.state.values():
            for v in state.values():v.zero_()
    logs=[];rec=torch.empty(steps,3,M,device=device)
    accum=torch.zeros_like(sketch);slope=torch.zeros_like(grad)
    prev=torch.zeros(L,H*8,device=device)
    ok=torch.zeros(L,dtype=torch.long,device=device)
    ema=torch.zeros_like(grad)
    with torch.no_grad():
        for i in range(steps):
            x.copy_(data[i]);graph.replay()
            rec[i].copy_(stats)
            accum.add_(sketch);slope.add_(grad)
            if (i+1)%WINDOW==0:
                now=F.normalize(accum.flatten(1),dim=-1)
                sim=(prev*now).sum(-1)
                ok=torch.where(sim>.8,ok+1,0)
                enable=(ok>=3)&(i+1>=WINDOW*6)
                ema.lerp_(slope/WINDOW,.25)
                delta=-.065*F.normalize(ema,dim=-1)*enable[:,None]
                logits.add_(delta).clamp_(-2.,2.)
                logs.append(torch.cat([sim[:,None],enable[:,None].float(),logits.softmax(-1),delta],dim=1).cpu().numpy())
                prev=now;accum.zero_();slope.zero_()
            if i+1 in ages:
                w=layers(logits)
                np.savez(out/f'net_{seed}_{i+1}.npz',weights=w.cpu().numpy(),**{f'w{k}':a.detach().cpu().numpy() for k,a in enumerate(p)})
                print('train',seed,i+1,round(time.monotonic()-t0,1),'accuracy',rec[max(0,i-99):i+1,2].mean(0).tolist(),'mix',w[-1].cpu().numpy().round(2).tolist(),flush=True)
    rec=rec.cpu().numpy()
    assert np.isfinite(rec).all() and np.isfinite(logs).all()
    assert np.allclose(rec[:WINDOW*6,:,-2],rec[:WINDOW*6,:,-1],atol=1e-6)
    np.savez_compressed(out/f'train_{seed}.npz',trace=rec,gates=np.stack(logs),data=hashlib.sha256(raw.tobytes()).hexdigest())
if __name__=='__main__':
    seed=int(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    ages=list(map(int,sys.argv[3:]))
    train(seed,max(ages),out,ages)
