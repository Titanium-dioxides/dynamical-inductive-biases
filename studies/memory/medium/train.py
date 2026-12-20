"""One seed per run. All arms share the same data and fork from the same optimizer."""
from dynamic import *
import sys,time
from pathlib import Path
device='cuda'
def capture(f):
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):f()
    torch.cuda.current_stream().wait_stream(s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=f()
    return g,out
def save(obj,path):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)
def stage(seed,phase,tiny=False):
    begin=time.monotonic()
    short=[0,64,192,256] if tiny else [0,16384,98304,131072]
    end=160 if tiny else 90112
    extra=64 if tiny else 65536
    freeze=end+(extra if phase>=3 else 0)
    stages=[(0,short[1]),(short[1],short[2]),(short[2],short[3]),
            (end,short[2]+extra),(short[2]+extra,short[3]+extra)]
    lo,hi=stages[phase]
    dev=seed<94101
    if dev and phase==1 and not tiny:hi=24576
    win=8 if tiny else 1024
    freq=16 if tiny else 256
    root=Path('smoke' if tiny else 'pilot' if dev else 'runs')/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    ext=phase>=3
    common=phase in [2,4]
    arms=('shared',) if not phase else ('A','E') if ext else ARMS
    m=len(arms)
    custom=phase==1
    label='long' if ext else 'main'
    def target(t):return root/f'{label}_{t}.pt'
    if (root/f'done_{phase}').exists():return
    other=root/f'resume_{phase}.pt'
    restart=other.exists()
    if restart:
        start=torch.load(other,map_location=device,weights_only=True)
        lo=start['step']
    elif phase:
        source=root/f'main_{lo}.pt' if phase==3 else target(lo)
        start=torch.load(source,map_location=device,weights_only=True)
    if phase or restart:
        assert start['seed']==seed and start['step']==lo
        def fork(v):
            if v.ndim==0:return v.clone()
            return v[:m].expand(m,-1,-1).clone()
        raw=[fork(v) for v in start['params']]
    else:raw=[x.detach() for x in init(seed,device)]
    if phase==1 and not restart:assert all(torch.equal(x,x[:1].expand_as(x)) for x in raw)
    if common and not restart:assert torch.equal(start['w'],torch.full_like(start['w'],1/3))
    # Both branches receive exactly the same fade and common-training events.
    data=np.load('data/'+str(seed)+'.npy',mmap_mode='r')
    idx=np.arange(lo,hi)
    if ext:idx=np.where(idx<freeze,idx-end+short[3],idx-extra)
    data=torch.as_tensor(data[idx],device=device)
    print('start',seed,phase,lo,hi,'models',m,'resume',restart,flush=True)
    p=[nn.Parameter(x.clone()) for x in raw]
    lr=torch.tensor(.0007,device=device)
    opt=torch.optim.AdamW(p,lr=lr,betas=(.9,.97),weight_decay=.01,capturable=True,fused=True)
    a=torch.zeros(L,3,device=device,requires_grad=True)
    alpha=torch.tensor(float(phase in (1,3)),device=device)
    buf=torch.zeros(B,S,5,device=device,dtype=torch.long)
    kernels=operators(device)
    proj=torch.tensor(np.random.default_rng(189).choice([-1.,1.],(H,8)),device=device,dtype=torch.float32)
    accum=torch.zeros((L,H,8),device=device)
    slope=torch.zeros_like(a)
    prev=torch.zeros((L,H*8),device=device)
    ok=torch.zeros(L,dtype=torch.long,device=device)
    ema=torch.zeros_like(a)
    def step():
        opt.zero_grad(set_to_none=True)
        a.grad=None
        y=buf[None].expand(m,-1,-1,-1)
        w=mix(a,arms,alpha)
        filt=kernels
        if custom:
            coeff=(a.detach().softmax(-1)[:,:,None,None]*kernels[0]).sum(1)
            filt=kernels+(coeff,)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,act,gain=forward(p,y[:,:,:,:4],w,filt,alpha,custom,measure=True)
            loss=F.cross_entropy(logits.reshape(-1,V),y[:,:,:,1:].reshape(-1),reduction='none').reshape(m,B,S,T)
            obj=loss.mean((1,2,3))
        obj.sum().backward()
        with torch.no_grad():
            norm=torch.stack([q.grad.flatten(1).square().sum(1) for q in p]).sum(0).sqrt()
            clip=norm.clamp_min(1.).reciprocal()[:,None,None]
            for q in p:q.grad.mul_(clip)
            opt.step()
            if not common:
                z=torch.stack(act).reshape(L,B*S,H)
                z=z-z.mean(1,keepdim=True)
                accum.add_(z.transpose(1,2)@(z@proj)-z.square().sum(1).unsqueeze(-1)*proj)
                if phase:slope.add_(a.grad)
            hit=(logits[:,:,:,2].argmax(-1)==y[:,:,:,3]).float().mean((1,2))
            sample=torch.cat(gain,1)
            return torch.stack([obj,hit,norm,sample.square().mean(1).sqrt()],1),sample
    graph,(stats,sample)=capture(step)
    logs=[];trajectory=[]
    keys=('step','exp_avg','exp_avg_sq')
    def snapshot(t,full):
        out=dict(seed=seed,params=[x.detach() for x in p],w=mix(a,arms,alpha),arms=arms,alpha=float(alpha),phase=phase,step=t)
        if full:
            out.update(prev=prev,ok=ok,ema=ema,a=a.detach(),adam=[[opt.state[x][k] for k in keys] for x in p])
        return out
    with torch.no_grad():
        for i,(x,v) in enumerate(zip(p,raw)):
            x.copy_(v)
            for j,k in enumerate(keys):
                st=opt.state[x][k]
                if restart or (phase and not common):st.copy_(fork(start['adam'][i][j]))
                else:st.zero_()
        if restart or (phase and not common):
            for v,name in [(prev,'prev'),(ok,'ok'),(ema,'ema'),(a,'a')]:v.copy_(start[name])
            if restart:
                logs=start['logs'].cpu().numpy().tolist()
                trajectory=start['track'].cpu().numpy().tolist()
                alpha.fill_(start['alpha'])
        if phase or restart:del start
        del raw
        accum.zero_();slope.zero_()
        if not phase and not restart:save(snapshot(0,False),target(0))
        if common and not restart:
            assert all(not x.any() for v in p for x in opt.state[v].values())
        series=torch.empty(freq,m,4,device=device)
        for t in range(lo+1,hi+1):
            if (t-1)%win==0:torch.cuda.manual_seed(seed*10000+(t-1)//win)
            if common or phase==0:
                age=t-stages[phase][0]
                warm=8 if tiny else (512 if common else 2048)
                if age<=warm:lr.fill_(.0007*age/warm)
            elif t>freeze:alpha.fill_((hi-t)/(hi-freeze))
            buf.copy_(data[t-lo-1])
            graph.replay()
            series[(t-1)%freq].copy_(stats)
            if t%freq==0:
                summary=series.mean(0).cpu()
                assert torch.isfinite(summary).all(),t
                qt=torch.quantile(sample.abs(),sample.new_tensor([.5,.95,.99]),dim=1)
                logs.append(torch.cat([summary,qt.T.cpu()],1).tolist())
            if not common and t%win==0:
                now=F.normalize(accum.flatten(1),dim=-1)
                sim=(prev*now).sum(-1)
                ok=torch.where(sim>.9,ok+1,0)
                enable=(ok>=4)&(t<=freeze)&(phase!=0)
                if phase:
                    ema.lerp_(slope/win,.25)
                    a.sub_(.04*F.normalize(ema,dim=-1)*enable[:,None]).clamp_(-2,2)
                prev.copy_(now);accum.zero_();slope.zero_()
                trajectory.append(torch.cat([sim[:,None],enable[:,None],a.softmax(-1)],1).cpu().tolist())
            if t%2048==0 or t==lo+freq or t==hi:
                print('train',seed,phase,t,round(time.monotonic()-begin,1),summary[:,1].numpy().round(4),torch.cuda.max_memory_allocated()//2**20,flush=True)
            if t==hi or t==freeze or t%16384==0 or (common and t in [hi-31744,hi-28672]):
                assert all(torch.isfinite(x).all() for x in p)
                save(snapshot(t,phase==0 or (phase==1 and t==end and (seed<=94108 or tiny))),target(t))
                if t<hi:
                    obj=snapshot(t,True)
                    obj.update(logs=torch.tensor(logs),track=torch.tensor(trajectory))
                    save(obj,other)
                    del obj
                tmp=root/f'train_{phase}.tmp.npz'
                np.savez(tmp,train=logs,mixing=trajectory)
                tmp.replace(root/f'train_{phase}.npz')
        (root/f'done_{phase}').touch()
        print('done',seed,phase,flush=True)
if __name__=='__main__':stage(int(sys.argv[1]),int(sys.argv[2]),'smoke' in sys.argv)
