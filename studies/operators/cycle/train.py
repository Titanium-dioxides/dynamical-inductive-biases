from model import *
from schedule import streams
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

def train(steps,out,ages):
    t0=time.monotonic()
    device='cuda'
    raw=np.stack([streams(seed,steps)[:,1] for seed in SEEDS],axis=1)
    data=torch.tensor(raw,device=device)
    print('data',D,hashlib.sha256(raw.tobytes()).hexdigest(),flush=True)
    x=torch.zeros(len(SEEDS),B,S,T+1,device=device,dtype=torch.long)
    p=initall(device)
    logits=nn.Parameter(torch.zeros(M,L,3,device=device))
    opt=torch.optim.AdamW(p,lr=.0015,betas=(.9,.97),weight_decay=.01,capturable=True,fused=True)
    filt=kernel(device)
    proj=torch.tensor(np.random.default_rng(189).choice([-1.,1.],(H,8)),device=device,dtype=torch.float32)
    def save(age):
        tmp=out/f'tmp_{D}.npz'
        np.savez(tmp,weights=layers(logits).detach().cpu().numpy(),**{f'w{k}':a.detach().cpu().numpy() for k,a in enumerate(p)})
        tmp.replace(out/f'net_{D}_{age}.npz')
    def step():
        opt.zero_grad(set_to_none=True);logits.grad=None
        y=x.repeat_interleave(3,dim=0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            preds,patterns=train_forward(p,y[:,:,:,:T],layers(logits),filt)
            loss=F.cross_entropy(preds.reshape(-1,V),y[:,:,:,1:].reshape(-1),reduction='none').reshape(M,B,S,T)
            obj=loss.mean((1,2,3))
        obj.sum().backward()
        opt.step()
        with torch.no_grad():
            z=torch.stack([a.reshape(M,B*S,H) for a in patterns])
            z=z-z.mean(2,keepdim=True)
            stat=z.transpose(2,3)@(z@proj)-z.square().sum(2).unsqueeze(-1)*proj
            hit=(preds[:,:,:,2].argmax(-1)==y[:,:,:,3]).float().mean((1,2))
            return torch.stack((obj.detach(),loss.detach()[:,:,:,2].mean((1,2)),hit)),stat.transpose(0,1),logits.grad
    graph,(stats,sketch,grad)=capture(step)
    with torch.no_grad():
        for v,a in zip(p,initall(device)):v.copy_(a)
        for state in opt.state.values():
            for v in state.values():v.zero_()
    save(0)
    logs=[];dyn=[];rec=torch.empty(steps,3,M,device=device)
    accum=torch.zeros_like(sketch);slope=torch.zeros_like(grad)
    prev=torch.zeros(M,L,H*8,device=device)
    ok=torch.zeros(M,L,dtype=torch.long,device=device)
    ema=torch.zeros_like(grad)
    with torch.no_grad():
        for i in range(steps):
            x.copy_(data[i]);graph.replay()
            rec[i].copy_(stats)
            accum.add_(sketch);slope.add_(grad)
            if (i+1)%32==0:
                # Post-update weight norm, last pre-update gradient, Adam direction.
                records=[]
                for param in p[5::4]:
                    w=param.flatten(1)
                    g=param.grad.flatten(1)
                    st=opt.state[param]
                    u=(st["exp_avg"]/(st["exp_avg_sq"].sqrt()+1e-8)).flatten(1)
                    den=w.norm(dim=1).clamp_min(1e-9)
                    records.append(torch.stack((g.norm(dim=1)/den,u.norm(dim=1)/den,F.cosine_similarity(g,u),F.cosine_similarity(w,g)),dim=1))
                dyn.append(torch.stack(records,1))
            if (i+1)%WINDOW==0:
                now=F.normalize(accum.flatten(2),dim=-1)
                sim=(prev*now).sum(-1)
                ok=torch.where(sim>.8,ok+1,0)
                enable=(ok>=3)&(i+1>=WINDOW*6)
                ema.lerp_(slope/WINDOW,.25)
                delta=-.065*F.normalize(ema,dim=-1)*enable[...,None]
                logits.add_(delta).clamp_(-2.,2.)
                logs.append(torch.cat([sim[...,None],enable[...,None].float(),logits.softmax(-1),delta],dim=-1).cpu().numpy())
                prev=now;accum.zero_();slope.zero_()
            if (i+1)%2048==0 or i+1 in ages:
                a=rec[max(0,i-511):i+1,2].mean(0).reshape(-1,3).mean(0)
                print('progress',D,i+1,round(time.monotonic()-t0,1),a.cpu().numpy().round(4),torch.cuda.max_memory_allocated()//2**20,flush=True)
            if i+1 in ages:
                save(i+1)
                logs1=np.stack(logs)
                dyn1=torch.stack(dyn).cpu().numpy()
                trace=rec[:i+1].cpu().numpy()
                assert all(np.isfinite(x).all() for x in (trace,dyn1,logs1))
                np.savez_compressed(out/f'trace_{D}.npz',trace=trace,gates=logs1,dynamics=dyn1,data=hashlib.sha256(raw.tobytes()).hexdigest())
    print("complete",D,flush=True)
if __name__=="__main__":
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    steps=int(sys.argv[2]) if len(sys.argv)>2 else AGES[-1]
    train(steps,out,sorted(set([a for a in AGES if a<=steps]+[steps])))
