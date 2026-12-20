"""Exploratory matched controls for retaining the locations versus their owners."""
from association import sample, NPAIR, T0
from evaluate import *
from summarize import summarize as pack, METHODS, interval, save
STEPS=[0,2,8,16,32]
TAGS=['base','fast','mid','slow','layer1','layer2','layer3','all']
def inputs(seed):
    x,y,q,_,_,_=sample(seed)
    n=3*NPAIR
    row=np.arange(n)
    topic=np.repeat(np.arange(3),NPAIR)
    rng=np.random.default_rng(1841861+seed)
    # Pick two fresh labels and apply a bijection to that predicate only.
    u=rng.random((n,16))
    u[row[:,None],y[0]-O]=2.
    fresh=u.argsort(1)[:,:2]+O
    perm=np.tile(np.arange(16)+O,(n,1))
    perm[row[:,None],y[0]-O]=fresh
    perm[row[:,None],fresh-O]=y[0]
    alt=x[0].copy()
    touched=(alt[:,:,2]-R)//2==topic[:,None]
    alt[:,:,3]=np.where(touched,perm[row[:,None],alt[:,:,3]-O],alt[:,:,3])
    assert np.array_equal(alt[:,:,:3],x[0,:,:,:3])
    assert not (fresh[:,:,None]==y[0,:,None,:]).any()
    assert np.array_equal(np.sort(perm),np.tile(np.arange(16)+O,(n,1)))
    for actor in range(2):
        t=np.where(touched&(alt[:,:,1]==q[:,actor,1,None]),np.arange(T0)[None],-1).max(1)
        assert (alt[row,t,3]==fresh[:,actor]).all()
    # Common suffix excludes all four cities. Both other types are used.
    gap=np.zeros((n,32,T),int)
    gap[:,:,1]=q[row[:,None],rng.integers(2,size=(n,32)),1]
    gap[:,:,2]=R+2*((topic[:,None]+rng.integers(1,3,(n,32)))%3)+rng.integers(2,size=(n,32))
    gap[:,:,3]=u.argsort(1)[row[:,None],rng.integers(2,14,size=(n,32))]+O
    assert not (gap[:,:,3,None]==np.concatenate([y[0],fresh],axis=1)[:,None,:]).any()
    return np.concatenate([x,alt[None]]),np.concatenate([y,fresh[None]]),q,gap

@torch.inference_mode()
def run(seed,age):
    out=Path(f'runs/content_{seed}_{age}.npz')
    if out.exists():return
    p,w=load(Path(f'runs/net_{seed}_{age}.npz'))
    before=digest(p,w)
    x,y,q,gap=[torch.as_tensor(a,device='cuda') for a in inputs(seed)]
    n=len(q)
    state=None
    for t in range(T0):
        state=advance(p,expand(x[:,:,t].reshape(-1,T)),w,state)
    pred=[];effects=[]
    queries=expand(q.repeat(3,1,1).reshape(-1,3))
    def read(a):
        return advance([k[-1:] for k in p],queries[-1:,:4*n],w[-1:],a.repeat_interleave(2,2),read=True).argmax(-1).reshape(2,n,2)
    for j in range(33):
        if j in STEPS:
            scores=advance(p,queries,w,state.repeat_interleave(2,2),read=True)
            pred.append(scores.argmax(-1).reshape(M,3,n,2))
            if age==49152:
                v=torch.cat([state[:,-1:,:n],state[:,-1:,2*n:]],2)
                rev=v.roll(n,2)
                probes=[read(v)]
                for k in range(6):
                    a=v.clone()
                    if k<3:a[:,:,:,k]=rev[:,:,:,k]
                    else:a[k-3]=rev[k-3]
                    probes.append(read(a))
                probes.append(read(rev))
                assert torch.equal(probes[0],probes[-1].flip(0))
                effects.append(torch.stack(probes))
        if j<32:state=advance(p,expand(gap[:,j].repeat(3,1)),w,state)
    assert digest(p,w)==before
    np.savez_compressed(out,pred=torch.stack(pred).cpu().numpy(),target=y.cpu().numpy(),
              effects=torch.stack(effects).cpu().numpy() if effects else np.empty(0),model=before)
    print('content',seed,age,flush=True)

def set_score(pred,y):
    yes=(pred[...,None]==y[:,:,None,:]).any(-1)
    no=(pred[...,None]==y[::-1,:,None,:]).any(-1)
    return yes.astype(float)-no

def results():
    rows=[];causal=[]
    for seed in SEEDS:
        for age in [24576,49152]:
            with np.load(f'runs/content_{seed}_{age}.npz') as z:
                p=z['pred'];y=z['target'];e=z['effects']
                assert np.array_equal(y,inputs(seed)[1])
                with np.load(f'runs/assoc_{seed}_{age}.npz') as r:
                    assert str(r['model'])==str(z['model'])
                    assert (r['guess'][0]!=p[0,:,:2]).mean()<1e-4
            binding=(p[:,:,:2]==y[:2]).astype(float)-(p[:,:,:2]==y[1::-1])
            cities=set_score(p[:,:,[0,2]],y[[0,2]])
            for ki,k in enumerate(KINDS):
                ix=slice(ki*NPAIR,(ki+1)*NPAIR)
                for di,delay in enumerate(STEPS):
                    for mi,m in enumerate(METHODS):
                        bind=binding[di,mi,:,ix].mean()
                        loc=cities[di,mi,:,ix].mean()
                        rows.append(dict(seed=seed,age=age,kind=k,delay=delay,method=m,
                                binding=bind,locations=loc))
                    if age==49152:
                        d=set_score(e[di,:,:,ix],y[[0,2]][:,ix]).mean((1,2,3))
                        for i,tag in enumerate(TAGS):
                            causal.append(dict(seed=seed,kind=k,delay=delay,probe=tag,score=d[i],impact=(d[0]-d[i])*.5))
    pack('content',rows,['age','kind','delay','method'],['binding','locations'])
    pack('content_swap',causal,['kind','delay','probe'],['score','impact'])
    out=[]
    for kind in KINDS:
        for delay in STEPS:
            for metric in ['binding','locations']:
                def value(m,age=49152):
                    return np.array([r[metric] for r in rows if r['kind']==kind and r['method']==m and r['delay']==delay and r['age']==age])
                v=value('adaptive')
                for m in ['growth','fast','mid','slow','equal']:
                    b=value('adaptive',24576) if m=='growth' else value(m)
                    out.append(dict(kind=kind,delay=delay,metric=metric,contrast=m,**interval(v-b)))
    save('content_contrasts',out)

if __name__=='__main__':
    todo={(s,t) for s in SEEDS for t in (24576,49152)}
    while todo:
        for s,t in sorted(todo):
            if Path(f'runs/assoc_{s}_{t}.npz').exists():
                run(s,t)
                todo.remove((s,t))
        if todo:time.sleep(10)
    results()
