"""Shared warmup, exact forks, operator fade, optimizer reset. One process per shard."""
from dynamic import *
import sys,time,hashlib
from pathlib import Path
torch.set_grad_enabled(True)
device='cuda'
def capture(f):
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): f()
    torch.cuda.current_stream().wait_stream(s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): out=f()
    return g,out
def atomic(obj,file):
    tmp=file.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(file)
def stage(seeds,path,phase,smoke=False):
    t0=time.monotonic()
    path.mkdir(exist_ok=True,parents=True)
    lo,hi=([0,64,192,256] if smoke else [0,16384,98304,131072])[phase:phase+2]
    end=160 if smoke else 90112
    win=8 if smoke else 1024
    freq=16 if smoke else 256
    checks=[0,lo,hi]+([128,160,208] if smoke else [32768,49152,65536,90112,99328,102400,114688])
    n=len(seeds)
    branches=phase>0
    custom=phase==1
    count=n*(C if branches else 1)
    data=torch.as_tensor(np.stack([np.load(f'data/{s}.npy',mmap_mode='r')[lo:hi] for s in seeds],axis=1),device=device)
    print('inputs',seeds,phase,tuple(data.shape),flush=True)
    if phase==0:
        pp=[[a[:1] for a in init(s,device)] for s in seeds]
        raw=[torch.cat(v,0).detach() for v in zip(*pp)]
    else:
        start=torch.load(path/f'net_{lo}.pt',map_location=device,weights_only=True)
        assert start['seeds']==seeds
        raw=[x.repeat_interleave(C,0) if custom else x for x in start['params']]
        if custom:
            assert all(torch.equal(x,x[::C].repeat_interleave(C,0)) for x in raw)
    p=[nn.Parameter(v.clone()) for v in raw]
    lr=torch.tensor(.001,device=device)
    opt=torch.optim.AdamW(p,lr=lr,betas=(.9,.97),weight_decay=.01,capturable=True,fused=True)
    idx=torch.arange(count,device=device)
    logit=torch.zeros(n,L,3,device=device,requires_grad=True)
    alpha=torch.tensor(float(custom),device=device)
    equal=torch.full((count,L,3),1/3,device=device)
    fixed=equal.clone()
    if custom:fixed[2::C]=fixed.new_tensor([0.,1.,0.])
    def weights():
        if not custom:return equal
        z=fixed.clone()
        z[::C]=logit.softmax(-1)
        return equal+alpha*(z-equal)
    buf=torch.zeros(n,B,S,T+1,device=device,dtype=torch.long)
    filt=operators(device)
    proj=torch.tensor(np.random.default_rng(189).choice([-1.,1.],(H,8)),device=device,dtype=torch.float32)
    accum=torch.zeros((L,n,H,8),device=device)
    slope=torch.zeros_like(logit)
    if custom:
        prev,ok=start['prev'],start['ok']
    else:
        prev=torch.zeros((L,n,H*8),device=device)
        ok=torch.zeros(L,n,dtype=torch.long,device=device)
    ema=torch.zeros_like(logit)
    def step():
        opt.zero_grad(set_to_none=True)
        logit.grad=None
        y=buf.repeat_interleave(C,0) if branches else buf
        w=weights()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,act,gain=forward(p,y[:,:,:,:4],w,filt,alpha,custom,measure=True)
            loss=F.cross_entropy(logits.reshape(-1,V),y[:,:,:,1:].reshape(-1),reduction='none').reshape(count,B,S,T)
            obj=loss.mean((1,2,3))
        obj.sum().backward()
        with torch.no_grad():
            norm=torch.stack([q.grad.flatten(1).square().sum(1) for q in p]).sum(0).sqrt()
            clip=norm.clamp_min(1.).reciprocal()[:,None,None]
            for q in p:q.grad.mul_(clip)
            opt.step()
            if phase!=2:
                z=torch.stack([a[::C] if branches else a for a in act]).reshape(L*n,B*S,H)
                z=z-z.mean(1,keepdim=True)
                diag=z.square().sum(1).unsqueeze(-1)*proj
                accum.add_((z.transpose(1,2)@(z@proj)-diag).reshape_as(accum))
            if custom:slope.add_(logit.grad)
            hit=(logits[:,:,:,2].argmax(-1)==y[:,:,:,3]).float().mean((1,2))
            # Matched subsample of gain values for per-window quantiles.
            sample=torch.stack([v[:,::53,2,::17] for v in gain],1).flatten(1)
            return torch.stack([obj,hit,norm,sample.square().mean(1).sqrt()],1),sample
    g,(stats,sample)=capture(step)
    logs=[];trajectory=[]
    def save(t):
        out=dict(seeds=seeds,params=[a.detach() for a in p],w=weights().detach(),alpha=float(alpha),phase=phase,age=t)
        if phase==0 and t==hi:
            out.update(prev=prev,ok=ok,adam=[[opt.state[a][k] for k in ('step','exp_avg','exp_avg_sq')] for a in p])
        atomic(out,path/f'net_{t}.pt')
    with torch.no_grad():
        for a,x in zip(p,raw):a.copy_(x)
        for i,a in enumerate(p):
            for j,k in enumerate(('step','exp_avg','exp_avg_sq')):
                v=opt.state[a][k]
                if custom:
                    old=start['adam'][i][j]
                    v.copy_(old.repeat_interleave(C,0) if j else old)
                else:v.zero_()
        accum.zero_();slope.zero_()
        if phase==0:save(0)
        if phase==2:
            assert all(not x.any() for a in p for x in opt.state[a].values())
            assert torch.equal(start['w'],equal)
        series=torch.empty(freq,count,4,device=device)
        for t in range(lo+1,hi+1):
            if phase!=1:
                warmup=2048 if phase==0 else 512
                if smoke:warmup=8
                if t-lo<=warmup:lr.fill_(.001*(t-lo)/warmup)
            elif t>end:alpha.fill_((hi-t)/(hi-end))
            buf.copy_(data[t-lo-1])
            g.replay()
            series[(t-1)%freq].copy_(stats)
            if t%freq==0:
                summary=series.mean(0).cpu()
                assert torch.isfinite(summary).all(),t
                quant=torch.quantile(sample.abs(),sample.new_tensor([.5,.95,.99]),dim=1)
                logs.append(torch.cat([summary,quant.T.cpu()],1).numpy())
            if phase!=2 and t%win==0:
                now=F.normalize(accum.flatten(2),dim=-1)
                sim=(prev*now).sum(-1)
                ok=torch.where(sim>.9,ok+1,0)
                enable=(ok.T>=4)&(t<=end)&custom
                if custom:
                    ema.lerp_(slope/win,.25)
                    logit.sub_(.04*F.normalize(ema,dim=-1)*enable[...,None]).clamp_(-2,2)
                prev.copy_(now);accum.zero_();slope.zero_()
                trajectory.append(torch.cat((sim.T[...,None],enable[...,None].float(),logit.softmax(-1)),2).cpu().numpy())
            if t%2048==0 or t in checks or (smoke and t%32==0) or t==lo+freq:
                print('train',phase,t,round(time.monotonic()-t0,2),summary[:,1].view(n,-1).mean(0).numpy().round(4),torch.cuda.max_memory_allocated()//2**20,flush=True)
            if t in checks:
                save(t)
                np.savez(path/f'progress_{phase}.npz',train=logs,mixing=trajectory)
        assert all(torch.isfinite(a).all() for a in p)
        print('done',phase,flush=True)
if __name__=='__main__':
    shard=int(sys.argv[1])
    smoke='smoke' in sys.argv
    seeds=list(range(94101+4*shard,94105+4*shard))
    path=Path('smoke' if smoke else 'runs')/str(shard)
    stage(seeds,path,int(sys.argv[2]),smoke)
