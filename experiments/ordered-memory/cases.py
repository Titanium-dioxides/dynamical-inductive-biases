"""Matched name-swap trials derived from the prior synthetic language experiment."""
from stories import *
NPAIR=192
T0=64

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
        query[:,:,2]=R+2*k+rng.integers(2,size=(NPAIR,1))
        # Both target locations and two foils recur equally in other facts.
        table=rng.random((NPAIR,16))
        r=np.arange(NPAIR)[:,None]
        table[r,a[take]-O]=2.
        places=np.concatenate([a[take],table.argsort(1)[:,:2]+O],axis=-1)
        perm=rng.random((NPAIR,4)).argsort(1)
        order=rng.random((NPAIR,8,4)).argsort(2).reshape(NPAIR,32)
        gap=np.zeros((NPAIR,32,4),int)
        gap[:,:,1]=ids[take][r,order//2]
        gap[:,:,2]=R+2*((k+1+order%2)%3)+rng.integers(2,size=(NPAIR,32))
        gap[:,:,3]=places[r,perm[r,order]]
        assert ((gap[:,:,2]-R)//2!=k).all()
        assert np.array_equal(np.sort(gap[:,:,3]),np.repeat(np.sort(places),8,axis=1))
        assert np.array_equal(targets[0],targets[1,:,::-1])
        ans.append((history,targets,query,gap))
    return [np.concatenate(ls,axis=int(j in [0,1])) for j,ls in enumerate(zip(*ans))]
