"""Frozen tests only. The evaluation sequences, target symbols and readouts never enter training."""
from model import *

def lookup(seed,n,gap):
    rng=np.random.default_rng([31954,seed])
    ids=rng.random((n,16)).argsort(1)[:,:6]+1
    places=rng.random((n,16)).argsort(1)[:,:4]+23
    ix=np.arange(n)[:,None]
    order=rng.random((n,4)).argsort(1)
    h=np.zeros((n,4+gap,4),int)
    h[:,:4,1]=ids[ix,order]
    h[:,:4,2]=21
    h[:,:4,3]=places[ix,order]
    if gap:
        h[:,4:,1]=ids[ix,rng.integers(0,4,(n,gap))]
        h[:,4:,2]=rng.integers(17,21,(n,gap))
        h[:,4:,3]=places[ix,rng.random((n,gap//4,4)).argsort(2).reshape(n,gap)]
    q=np.zeros((n,4,4),int)
    q[:,:,1]=ids[:,:4]
    q[:,:,2]=22
    assert np.array_equal(h[ix,order.argsort(1),3],places)
    return h.repeat(4,axis=0),q.reshape(-1,4),places.repeat(4,axis=0),np.tile(np.arange(4),n)

def arithmetic(seed,n,task,length):
    # Four counterfactual continuations of the same eight demos, one per correct location.
    rng=np.random.default_rng([12831,seed,task=='count',length])
    names=rng.random((n,16)).argsort(1)[:,:2]+1
    places=rng.random((n,16)).argsort(1)[:,:5]+23
    sequences=[]
    def symbols(commands):
        return int((commands==0).sum() if task=='count' else commands.sum())%4
    def commands_for(a,size):
        while True:
            c=rng.integers(0,4,size)
            if symbols(c)==a:return c
    for j in range(n):
        who,ask=names[j]
        def event(c):return (0,who,17+c,places[j,4])
        prefix=[]
        for _ in range(2):
            for a in rng.permutation(4):
                prefix.extend(event(c) for c in commands_for(a,3))
                prefix.append((0,ask,21,places[j,a]))
        for a in range(4):
            commands=commands_for(a,length)
            seq=prefix+[event(c) for c in commands]
            assert symbols(np.array([s[2]-17 for s in seq[-length:]]))==a
            sequences.append(seq)
    q=np.zeros((n,4),int)
    q[:,1]=names[:,1]
    q[:,2]=21
    return np.asarray(sequences),q.repeat(4,0),places[:,:4].repeat(4,0),np.tile(np.arange(4),n)

def tensor(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.long)

def probe(z,y,c):
    # Per-arm analytic ridge readout. Fit on other streams, positions 1..32 only.
    n=z.size(1)//2
    train=z[:,:n,:32].reshape(M,-1,12).double()
    mu=train.mean(1,keepdim=True)
    sd=train.std(1,keepdim=True).clamp_min(1.e-7)
    def design(x):
        v=(x.reshape(M,-1,12).double()-mu)/sd
        return torch.cat((v,torch.ones_like(v[:,:,:1])),2)
    X=design(train)
    reg=torch.eye(13,device='cuda',dtype=X.dtype)*(.001*X.size(1))
    reg[-1,-1]=0
    beta=torch.linalg.solve(X.transpose(1,2)@X+reg,X.transpose(1,2)@F.one_hot(y[:n,:32].flatten(),c).double())
    assert torch.isfinite(beta).all()
    return (design(z[:,n:])@beta).argmax(2).reshape(M,n,64)

@torch.no_grad()
def assess(seed,p,w,path,small=False):
    n=4 if small else 64
    scores={};raw={}
    def rollout(h,mode,features=False):
        state=torch.zeros(L,M,len(h),3,H,device='cuda')
        keep=torch.ones(M,len(h),device='cuda',dtype=torch.bool)
        traces=[];angles=[]
        data=tensor(h)
        for j in range(0,data.size(1),W):
            x=data[:,j:j+W]
            aux={} if features else None
            _,state=chunk(p,x,w,state,keep,kernel(x.size(1),'cuda'),mode=mode,aux=aux)
            if features:
                traces.append(aux['post']);angles.append(aux['angles'])
        if features:return torch.cat(traces,2),torch.cat(angles,2)
        return state
    def query(q,state,mode):
        keep=torch.ones(M,len(q),device='cuda',dtype=torch.bool)
        logits,_=chunk(p,tensor(q)[:,None],w,state,keep,kernel(1,'cuda'),mode=mode)
        logits=logits[:,:,0,2]
        assert torch.isfinite(logits).all()
        return logits
    def direct(tag,data):
        h,q,candidates,target=data
        choices=tensor(candidates)
        labels=tensor(target)
        raw[tag+'_label']=target
        raw[tag+'_options']=candidates
        for mode in ['native','off','clear','query_roll']:
            if mode=='native':original=rollout(h,'native')
            st=original
            if mode=='off':st=rollout(h,mode)
            if mode=='clear':st=torch.zeros_like(original)
            if mode=='query_roll' and not tag.startswith('lookup'):continue
            logits=query(q,st,mode)
            pred=logits.gather(2,choices[None].expand(M,-1,-1)).argmax(-1)
            free=logits.argmax(-1)
            key=tag+('' if mode=='native' else '_'+mode)
            raw[key]=pred.cpu().numpy().astype(np.int16)
            raw[key+'_free']=free.cpu().numpy().astype(np.int16)
            scores[key]=(100*(pred==labels).float().mean(1)).tolist()
            scores[key+'_free']=(100*(free==choices.gather(1,labels[:,None]).T).float().mean(1)).tolist()
            if mode=='clear' and not tag.startswith('lookup'):
                assert np.equal(scores[key],25.).all()
            if tag.startswith('lookup'):
                scores[key+'_alternate']=(100*(pred==(labels+1)%4).float().mean(1)).tolist()
    direct('lookup0',lookup(seed,n,0))
    direct('lookup',lookup(seed,n,16))
    for task in ['count','sum']:
        for length in (8,32):
            direct(task+str(length),arithmetic(seed,n,task,length))
    # Stronger diagnostic independent of the demonstrations: random iid events, held-out streams.
    rng=np.random.default_rng([523141,seed])
    key=rng.integers(0,4,(n*4,64))
    x=np.zeros((n*4,64,4),int)
    x[:,:,1]=key+1
    x[:,:,2]=17
    x[:,:,3]=23+rng.integers(0,4,key.shape)
    time=np.broadcast_to(np.arange(1,65),key.shape)
    tests=[('count',(key==0).cumsum(1),4),('sum',key.cumsum(1),4),('clock',time,16),('parity',time,2)]
    for mode in ['native','off']:
        feat,ang=rollout(x,mode,True)
        if mode=='native':
            raw['angle_sample']=ang[:,:16].cpu().numpy()
            raw['trace_sample']=feat[:,:16].cpu().numpy()
            scores['angle_std']=ang[:,:,:,0].flatten(1).std(1).tolist()
        for task,target,c in tests:
            y=tensor(target%c)
            pred=probe(feat,y,c)
            labels=y[n*2:]
            raw[task+'_probe_label']=labels.cpu().numpy().astype(np.int16)
            raw[task+'_probe_'+mode]=pred.cpu().numpy().astype(np.int16)
            for start,name in [(0,'near'),(32,'far')]:
                sl=slice(start,start+32)
                true=labels[:,sl].flatten()
                hit=pred[:,:,sl].flatten(1)==true
                acc=torch.stack([hit[:,true==i].float().mean(1) for i in range(c)]).mean(0)
                scores[task+'_'+name+('_off' if mode=='off' else '')]=(100*acc).tolist()
    assert all(np.isfinite(x).all() for x in scores.values())
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,**raw,w=w.cpu().numpy())
    tmp.replace(path.with_suffix('.npz'))
    record(dict(seed=seed,arms=ARMS,n=n,metrics=scores),path)
    return scores
