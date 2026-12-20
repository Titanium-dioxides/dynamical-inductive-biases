from model import *
from assess import assess
import time,sys,subprocess,fcntl

def train(seed,root=Path('runs'),small=False,stop=None):
    directory=root/str(seed)
    directory.mkdir(parents=True,exist_ok=True)
    guard=open(directory/'lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sig=digest()
    if (directory/'done').exists():
        assert (directory/'done').read_text()==sig
        return
    win,warm,total,ages=(32,32,224,(0,128,224)) if small else (WINDOW,16384,TOTAL,AGES)
    last=directory/'resume.pt'
    start=time.monotonic()
    raw=[v.detach().repeat(M,1,1) for v in init(seed,'cuda')]
    controller=np.random.default_rng(seed*943).normal(0,.12/np.sqrt(D),(D+1,2)).astype(np.float32)
    controller[-1]=0.
    raw.append(torch.tensor(controller,device='cuda')[None].repeat(M,1,1))
    p=[nn.Parameter(v.clone()) for v in raw]
    lr=torch.tensor(.0007,device='cuda')
    opt=torch.optim.AdamW(p,lr=lr,betas=(.9,.97),weight_decay=.01,fused=True,capturable=True)
    a=torch.zeros((M,L,3),device='cuda',requires_grad=True)
    state=torch.zeros(L,M,B,3,H,device='cuda')
    x=torch.zeros((B,W,5),device='cuda',dtype=torch.long)
    keep=torch.zeros((M,B),device='cuda',dtype=torch.bool)
    proj=torch.tensor(np.random.default_rng(189).choice([-1.,1.],(H,8)),device='cuda',dtype=torch.float32)
    accum=torch.zeros(M,L,H,8,device='cuda')
    prev=torch.zeros(M,L,H*8,device='cuda')
    ema=torch.zeros_like(a)
    slope=torch.zeros_like(a)
    ok=torch.zeros(M,L,device='cuda',dtype=torch.long)
    k=kernel(W,'cuda')
    def step():
        opt.zero_grad(set_to_none=True)
        a.grad=None
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,out=chunk(p,x[:,:,:4],mix(a),state,keep,k,(accum,proj))
            target=x[None,:,:,1:].expand(M,-1,-1,-1)
            loss=F.cross_entropy(logits.reshape(-1,V),target.reshape(-1),reduction='none').view(M,B,W,T)
            obj=loss.mean((1,2,3))
        obj.sum().backward()
        with torch.no_grad():
            norm=torch.stack([q.grad.flatten(1).square().sum(1) for q in p]).sum(0).sqrt()
            scale=norm.clamp_min(1).reciprocal()[:,None,None]
            for q in p:q.grad.mul_(scale)
            opt.step()
            slope.add_(a.grad)
            state.copy_(out)
            correct=(logits[:,:,:,2].argmax(-1)==x[None,:,:,3]).float()
            return torch.stack([obj,loss[:,:,:,2].mean((1,2)),correct.mean((1,2)),correct[:,:,0].mean(1),norm,p[-1].grad.flatten(1).norm(dim=1)],1)
    stream_=torch.cuda.Stream()
    stream_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream_):
        for _ in range(3):step()
    torch.cuda.current_stream().wait_stream(stream_)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):stats=step()
    keys=('step','exp_avg','exp_avg_sq')
    history=[]
    lo=0
    def evaluate(t):
        dest=directory/f'eval_{t}.json'
        if dest.exists() and dest.with_suffix('.npz').exists():return
        w=mix(a)
        scores=assess(seed,p,w,dest,small)
        print('eval',seed,t,'lookup',np.round(scores['lookup'],3),'count-probe',np.round(scores['count_far'],3),flush=True)
    with torch.no_grad():
        for q,v in zip(p,raw):
            q.copy_(v)
            for key in keys:opt.state[q][key].zero_()
        del raw
        state.zero_();accum.zero_();slope.zero_()
        if last.exists():
            ck=torch.load(last,map_location='cuda',weights_only=True)
            assert ck['sig']==sig and ck['seed']==seed
            lo=ck['t']
            history=ck['history']
            for q,v,mom in zip(p,ck['p'],ck['adam']):
                q.copy_(v)
                for key,value in zip(keys,mom):opt.state[q][key].copy_(value)
            for dst,key in [(a,'a'),(ema,'ema'),(prev,'prev'),(ok,'ok'),(state,'state')]:
                dst.copy_(ck[key])
            del ck
        else:
            assert all(torch.equal(q[0:1].expand_as(q),q) for q in p)
        print('begin',seed,lo,total,'lock',sig,flush=True)
        if lo in ages:evaluate(lo)
        series=torch.empty((win,M,6),device='cuda')
        for u in range(lo,total,win):
            text,mask=stream(seed,u//win,win)
            data=torch.as_tensor(text,device='cuda',dtype=torch.long)
            masks=torch.as_tensor(mask,device='cuda')
            for j in range(win):
                t=u+j+1
                if t<=min(warm,2048):lr.fill_(.0007*t/min(warm,2048))
                x.copy_(data[j]);keep.copy_(masks[j])
                graph.replay()
                series[j].copy_(stats)
            means=series.mean(0).cpu().numpy()
            assert np.isfinite(means).all(),t
            if not u:
                assert (means[:2,5]==0).all() and (means[2:,5]>0).all(),means[:,5]
            sim,on=advance(a,prev,ok,ema,accum,slope,t,win,warm)
            assert torch.isfinite(a).all() and torch.isfinite(ema).all()
            info=dict(step=t,train=means.tolist(),similarity=sim.tolist(),enabled=on.tolist(),mix=mix(a).tolist(),
                      eligible=B*(win-win*W//DOC),kept=mask.sum((0,2)).tolist(),
                      text_sha=hashlib.sha256(text.tobytes()).hexdigest(),mask_sha=hashlib.sha256(mask.tobytes()).hexdigest())
            history.append(info)
            elapsed=time.monotonic()-start
            print('train',seed,t,round(elapsed,2),'loss',means[:,0].round(4),'active',on.sum(1).tolist(),
                  'peakMiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
            record(dict(seed=seed,step=t,elapsed=elapsed,from_step=lo,window=info),directory/'progress.json')
            if small or t%8192==0 or t in ages:
                ck=dict(seed=seed,sig=sig,t=t,p=[q.detach() for q in p],a=a,ema=ema,prev=prev,ok=ok,state=state,
                        adam=[[opt.state[q][key] for key in keys] for q in p],history=history)
                atomic_save(ck,last)
                record(history,directory/'history.json')
                if t in ages:
                    atomic_save(dict(seed=seed,sig=sig,t=t,p=ck['p'],w=mix(a),arms=ARMS),directory/f'model_{t}.pt')
            if t in ages:evaluate(t)
            if stop==t:return
    (directory/'done').write_text(sig)
    print('complete',seed,flush=True)

if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','locked.sha256'],check=True)
    seed=int(sys.argv[1])
    assert seed in SEEDS
    train(seed)
