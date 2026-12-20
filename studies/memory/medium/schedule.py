"""Reinterleave whole utterances. Never change order within a predicate family."""
import numpy as np
from stories import S,B,corpus,R
SEEDS=tuple(range(89101,89107))
STEPS=(8192,24576,36864)
METHODS=('node','marginal','linked')
LABELS=[f'{s}_{m}' for s in ('iid','gap') for m in METHODS]

def gap_order(x,rng):
    n=len(x)
    ix=np.arange(n)[:,None]
    pos=np.arange(S)[None,:]
    target=rng.integers(0,3,(n,1))
    mask=((x[:,:,2]-R)//2)==target
    count=mask.sum(1,keepdims=True)
    length=np.minimum(rng.integers(8,41,(n,1)),S-count)
    # Leave >=12 time slots on both sides, not necessarily from the focal topic.
    start=rng.integers(12,S-12-length+1)
    hole=(pos>=start)&(pos<start+length)
    ranks=(rng.random((n,S))+hole).argsort(1).argsort(1)
    take=ranks<count
    assert not (take&hole).any()
    original_grouped=(pos+S*(~mask)).argsort(1)
    rank=np.where(take,take.cumsum(1)-1,count+(~take).cumsum(1)-1)
    perm=original_grouped[ix,rank]
    assert (np.sort(perm,axis=1)==pos).all()
    for group in (take,~take):
        assert (np.diff(perm[group].astype('int64')+np.broadcast_to(ix*S,perm.shape)[group])>0).all()
    return x[ix,perm]

def streams(seed,steps):
    raw=corpus(seed,steps)
    rng=np.random.default_rng(8902241+seed)
    other=np.empty_like(raw)
    for i in range(0,steps,512):
        src=raw[i:i+512]
        other[i:i+512]=gap_order(src.reshape(-1,S,5),rng).reshape(src.shape)
    return np.stack([raw,other],axis=1)
