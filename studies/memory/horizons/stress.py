"""Matched 32-event interference and revision after 64 natural events."""
from content import *
from summarize import save,interval
SCENARIOS=['distinct','overlap']
def distractors(seed):
    x,y,q,g=inputs(seed)
    rng=np.random.default_rng(seed+309517)
    n=len(q)
    idx=np.arange(n)
    cities=np.concatenate([y[0],y[2]],axis=1)
    assert (np.diff(np.sort(cities,axis=1))>0).all()
    vals=rng.random((n,16))
    vals[idx[:,None],cities-O]=2.
    fresh=vals.argsort(1)[:,:4]+O
    shuffle=rng.random((n,4)).argsort(1)
    ids=np.tile(np.arange(4),8).reshape(1,32)
    order=rng.random((n,8,4)).argsort(2).reshape(n,32)
    topic=np.repeat(np.arange(3),NPAIR)
    extra=g.copy()
    extra[:,:,1]=q[idx[:,None],order//2,1]
    extra[:,:,2]=R+2*((topic[:,None]+1+order%2)%3)+rng.integers(2,size=(n,32))
    assert ((extra[:,:,2]-R)//2!=topic[:,None]).all()
    groups=[]
    for v in [fresh,cities]:
        e=extra.copy()
        e[:,:,3]=v[idx[:,None],shuffle[idx[:,None],order]]
        assert np.array_equal(np.sort(e[:,:,3]),np.repeat(np.sort(v),8,axis=1))
        groups.append(e)
    # Two new announcements per round. Each world adopts the other world's values.
    revision=np.zeros((2,n,8,4),int)
    revision[:,:,:,:3]=np.tile(q,(1,4,1))
    revision[:,:,:,2]=R+2*topic[None,:,None]+rng.integers(2,size=(n,8))
    revision[:,:,:,3]=np.tile(y[[2,0]],(1,1,4))
    return x[[0,2]],y[[0,2]],q,np.stack(groups),revision

@torch.inference_mode()
def stress(seed):
    out=Path(f'runs/stress_{seed}.npz')
    if out.exists():return
    p,w=load(Path(f'runs/net_{seed}_49152.npz'))
    before=digest(p,w)
    x,y,q,g,rev=[torch.as_tensor(a,device='cuda') for a in distractors(seed)]
    n=len(q)
    s=None
    for t in range(T0):s=advance(p,expand(x[:,:,t].reshape(-1,T)),w,s)
    def ask(state):
        return advance(p,expand(q.repeat(2,1,1).reshape(-1,3)),w,state.repeat_interleave(2,2),read=True).argmax(-1).reshape(M,2,n,2)
    def test(z,tail,steps):
        result=[]
        for j in range(tail.shape[2]):
            z=advance(p,expand(tail[:,:,j].reshape(-1,T)),w,z)
            if j+1 in steps:result.append(ask(z))
        return torch.stack(result)
    result=torch.stack([test(s,g[k][None].expand(2,-1,-1,-1),[4,8,16,32]) for k in [0,1]])
    rep=test(s,rev,[2,4,8])
    assert before==digest(p,w)
    np.savez_compressed(out,test=result.cpu().numpy(),revision=rep.cpu().numpy(),
                         target=y.cpu().numpy(),model=before)
    print('stress',seed,flush=True)

def analyze():
    rows=[]
    for s in SEEDS:
        with np.load(f'runs/stress_{s}.npz') as f:
            y=f['target'];test=f['test'];rev=f['revision']
            with np.load(f'runs/pred_{s}_49152.npz') as z:assert str(f['model'])==str(z['model'])
        assert np.array_equal(y,distractors(s)[1])
        for scenario,p,target,steps in [('distinct',test[0],y,[4,8,16,32]),('overlap',test[1],y,[4,8,16,32]),('revision',rev,y[::-1],[1,2,4])]:
            score=set_score(p,target)
            right=(p==target)
            for ki,k in enumerate(KINDS):
                ix=slice(ki*NPAIR,(ki+1)*NPAIR)
                for mi,m in enumerate(METHODS):
                    for di,j in enumerate(steps):
                        vals=score[di,mi,:,ix]
                        rows.append(dict(seed=s,kind=k,method=m,scenario=scenario,step=j,
                                locations=vals.mean(),correct_pair=(vals>0).mean(),opposite=(vals<0).mean(),
                                person=right[di,mi,:,ix].mean()))
    pack('stress',rows,['kind','method','scenario','step'],['locations','correct_pair','opposite','person'])
    changes=[]
    for k in KINDS:
        for t in (4,8,16,32):
            def vals(m,scenario):
                return np.array([r['locations'] for r in rows if r['kind']==k and r['step']==t and r['method']==m and r['scenario']==scenario])
            v=vals('adaptive','overlap')
            for m in ['distinct','fast','mid','slow','equal']:
                other=vals('adaptive','distinct') if m=='distinct' else vals(m,'overlap')
                changes.append(dict(kind=k,step=t,contrast=m,**interval(v-other)))
    save('stress_contrasts',changes)

if __name__=='__main__':
    for s in SEEDS:
        while not Path(f'runs/assoc_{s}_49152.npz').exists():time.sleep(7)
        stress(s)
    analyze()
