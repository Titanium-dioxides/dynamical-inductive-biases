"""Exploratory matched natural history. The second stream swaps names in one topic only."""
from evaluate import *
from summarize import save,interval,METHODS
NPAIR=192
T0=64
REG=['intact','control','collision']
READ=['original','fast','mid','slow','L1','L2','L3','swap']

def sample(seed):
    rng=np.random.default_rng(601719+seed)
    x=corpus(seed+887661,3*NPAIR)[:,:,:T0,:4].reshape(-1,T0,4).astype('int64')
    ans=[]
    for k in range(3):
        data=x[3*NPAIR*k:3*NPAIR*(k+1)]
        ix=np.arange(len(data))
        ids=np.stack((data[:,:,1].min(1),data[:,:,1].max(1)),1)
        mask=((data[:,:,2]-R)//2)==k
        fixed=data.copy()
        other=ids.sum(1)[:,None]-data[:,:,1]
        fixed[:,:,1]=np.where(mask,other,data[:,:,1])
        # independently extract the answers in both worlds
        def latest(s):
            hit=(s[:,:,1,None]==ids[:,None,:])&mask[:,:,None]
            t=np.where(hit,np.arange(T0)[None,:,None],-1).max(1)
            return s[ix[:,None],t,3],t
        a,t=latest(data)
        b,_=latest(fixed)
        take=np.flatnonzero((t.min(1)>=0)&(a[:,0]!=a[:,1]))[:NPAIR]
        assert len(take)==NPAIR and (a[take]==b[take,::-1]).all()
        history=np.stack([data[take],fixed[take]])
        assert (history[0,:,:,2:]==history[1,:,:,2:]).all()
        targets=np.stack([a[take],b[take]])
        query=np.zeros((NPAIR,2,3),int)
        query[:,:,1]=ids[take]
        query[:,:,2]=R+2*k+rng.integers(2,size=(NPAIR,2))
        # Two matched interference sentences with other predicates.
        extra=np.zeros((NPAIR,2,4),int)
        extra[:,:,1]=ids[take]
        extra[:,:,2]=R+2*((k+rng.integers(1,3,(NPAIR,2)))%3)+rng.integers(2,size=(NPAIR,2))
        vals=rng.random((NPAIR,16))
        vals[np.arange(NPAIR)[:,None],a[take]-O]=2.
        extra[:,:,3]=O+vals.argsort(1)[:,:2]
        stress=extra.copy()
        stress[:,:,3]=a[take][np.arange(NPAIR)[:,None],np.arange(2)^rng.integers(2,size=(NPAIR,1))]
        assert not (extra[:,:,3,None]==a[take,None,:]).any()
        ans.append((history,targets,query,extra,stress,T0-t[take]-1))
    return [np.concatenate(ls,axis=int(j in [0,1])) for j,ls in enumerate(zip(*ans))]

@torch.inference_mode()
def run(seed,age):
    out=Path(f'runs/assoc_{seed}_{age}.npz')
    if out.exists():return
    x,y,q,normal,conflict,lag=[torch.as_tensor(a,device='cuda') for a in sample(seed)]
    p,w=load(Path(f'runs/net_{seed}_{age}.npz'))
    before=digest(p,w)
    size=q.shape[0]
    def play(prev,z):
        for j in range(z.shape[2]):
            prev=advance(p,expand(z[:,:,j].reshape(-1,T)),w,prev)
        return prev
    a=play(None,x)
    def ask(s):
        return advance(p,expand(q.repeat(2,1,1).reshape(-1,3)),w,s.repeat_interleave(2,2),read=True).argmax(-1).reshape(M,2,size,2)
    guesses=torch.stack([ask(a)]+[ask(play(a,s[None].expand(2,-1,-1,-1))) for s in [normal,conflict]])
    alt=[k[-1:] for k in p]
    state=a[:,-1:]
    def read(z):
        return advance(alt,q.repeat(2,1,1).reshape(1,-1,3),w[-1:],z.repeat_interleave(2,2),read=True).argmax(-1).reshape(2,size,2)
    rev=state.roll(size,2)
    result=[read(state)]
    for j in range(6):
        z=state.clone()
        if j<3:z[:,:,:,j]=rev[:,:,:,j]
        else:z[j-3]=rev[j-3]
        result.append(read(z))
    result.append(read(rev))
    assert torch.equal(result[-1],result[0].flip(0))
    assert digest(p,w)==before
    np.savez_compressed(out,guess=guesses.cpu().numpy(),probe=torch.stack(result).cpu().numpy(),
             model=before,y=y.cpu().numpy(),lag=lag.cpu().numpy())
    print('paired',seed,age,flush=True)

def summarize():
    rows=[];pert=[]
    for seed in SEEDS:
        for age in (24576,49152):
            with np.load(f'runs/assoc_{seed}_{age}.npz') as f:
                guess=f['guess'];probe=f['probe'];y=f['y'];lag=f['lag']
                with np.load(f'runs/pred_{seed}_{age}.npz') as base:
                    assert str(base['model'])==str(f['model'])
            assert np.array_equal(y,sample(seed)[1])
            assert np.array_equal(probe[0],probe[-1,::-1])
            yes=guess==y
            rev=guess==y[::-1]
            score=yes.astype(float)-rev
            changes=(probe==y).astype(float)-(probe==y[::-1])
            for ki,k in enumerate(KINDS):
                ix=slice(ki*NPAIR,(ki+1)*NPAIR)
                for mi,m in enumerate(METHODS):
                    j=(slice(None),mi,slice(None),ix,slice(None))
                    d=score[j].mean((1,2,3))
                    rows.append(dict(seed=seed,age=age,kind=k,method=m,D=d[0],control=d[1],collision=d[2],
                        cost=d[1]-d[2],acc=yes[j][0].mean(),wrong=rev[j][0].mean(),
                        all4=yes[j][0].all((0,2)).mean()))
                d=changes[:,:,ix].mean((1,2,3))
                for i,tag in enumerate(READ):
                    pert.append(dict(seed=seed,age=age,kind=k,probe=tag,D=d[i],impact=.5*(d[0]-d[i])))
    from summarize import summarize as pack
    pack('association',rows,['age','kind','method'],['D','control','collision','cost','acc','wrong','all4'])
    pack('association_swap',pert,['age','kind','probe'],['D','impact'])
    out=[]
    for m in METHODS:
        for met in ['D','control','collision','cost','acc','all4']:
            def values(mode,age):
                return np.array([r[met] for r in rows if r['method']==mode and r['age']==age]).reshape(8,3).mean(1)
            a,b=values(m,49152),values(m,24576)
            for key,v in [('final',a),('growth',a-b),('adaptive-minus',values('adaptive',49152)-a)]:
                out.append(dict(method=m,metric=met,comparison=key,**interval(v)))
    save('association_comparisons',out)

if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),int(sys.argv[2]))
    else:
        todo={(s,t) for s in SEEDS for t in (24576,49152)}
        while todo:
            for s,t in sorted(todo):
                if Path(f'runs/pred_{s}_{t}.npz').exists():
                    run(s,t)
                    todo.remove((s,t))
            if todo:time.sleep(10)
        summarize()
