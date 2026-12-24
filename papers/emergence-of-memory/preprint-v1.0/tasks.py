from functools import lru_cache
import numpy as np
import hashlib
import next_sampler
def trainwindow(branch,u,n):
    assert branch in ('A','B')
    data=[next_sampler.batch(i,0)[int(branch=='B')] for i in range(u,u+n)]
    x=np.stack([z[0] for z in data]);k=np.stack([z[1] for z in data])
    assert np.all(k[:,::128]==0) and np.all(k.sum(1)==240)
    return x,k

# Scenarios share all filler tokens, resets, and the two event locations.
# First axis = order, second = binding, last = asked key.
def cube(x,starts,wr,q):
    for single in (0,1):
        for order in (0,1):
            for swap in (0,1):
                for key in (0,1):
                    y=x.copy()
                    positions=wr[:,::-1] if order else wr
                    y[positions,2]=x[wr,2]
                    y[positions,4]=x[wr[:,::-1] if swap else wr,4]
                    if single:y[positions[:,1-key],1]=2
                    y[q,2]=x[wr[:,key],2]
                    gold=y[positions[:,key],4].copy()
                    y[q,4]=0
                    yield y,gold
@lru_cache(None)
def panel(split):
    count={'smoke':1,'dev':4,'test':32}[split]
    source={'smoke':11,'dev':12,'test':13}[split]
    h=hashlib.sha256();data=[]
    for b in range(count):
        _,x,k,s,w,q=next_sampler.draw(b,source)
        views,labels=zip(*cube(x,s,w,q))
        views,labels=np.stack(views),np.stack(labels)
        assert views.shape==(16,256,5) and not views[:,q,4].any()
        assert (labels[0]!=labels[1]).all() and np.array_equal(labels[:8],labels[8:])
        for i in range(0,8,2):
            assert np.array_equal(np.where(views[i]!=views[i+1])[0],q)
            assert np.all(np.where(views[i]!=views[i+1])[1]==2)
            assert (views[i,q]==views[i^2,q]).all() and (labels[i]!=labels[i^2]).all()
            assert np.array_equal(labels[i],labels[i^4])
        for v in range(16):
            # Independent last marked matching-key oracle. Fillers may repeat either key.
            for start,ask,answer in zip(s,q,labels[v]):
                t=views[v,start:ask];hit=(t[:,1]==3)&(t[:,2]==views[v,ask,2])
                assert hit.sum()==1 and t[hit,4][0]==answer
            if v>=8:assert (views[v]!=views[v-8]).sum()==len(q)
        metadata=np.stack((w[:,0]-s,w[:,1]-w[:,0]-1,q-w[:,1]-1),axis=-1)
        batch=(views,k,q,labels,metadata)
        for v in batch:h.update(v.tobytes())
        data.append(batch)
    return data,None,h.hexdigest()

def scores(pred,gold,nll):
    # pred [models,16,scenes]. Full vocabulary top-1. Every denominator is explicit.
    hit=pred==gold[None]
    res={}
    for i,name in [(0,'double'),(8,'single')]:
        t=hit[:,i:i+8].reshape(len(pred),2,2,2,-1)
        res[name]=dict(scenes=t.shape[-1],correct=t.mean((1,2,3,4)).tolist(),
             both_keys=t.all(3).mean((1,2,3)).tolist(),both_bindings=t.all(2).mean((1,2,3)).tolist(),
             four=t.all((2,3)).mean((1,2)).tolist(),eight=t.all((1,2,3)).mean(1).tolist(),
             first=np.stack([t[:,0,:,0],t[:,1,:,1]],axis=1).mean((1,2,3)).tolist(),last=np.stack([t[:,0,:,1],t[:,1,:,0]],axis=1).mean((1,2,3)).tolist(),
             nll=nll[:,i:i+8].mean((1,2)).tolist())
    return res
