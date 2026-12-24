"""Paired single and double marked episodes. Only a distractor's type differs."""
import numpy as np
def draw(step,source,count=8):
    # Two independent pairs of key/value assignments per 32-record block.
    # Episodes have complementary lengths with resets before each. No absolute positions across records.
    rng=np.random.default_rng([99202436,source,step])
    n=count*2
    lengths=rng.integers(4,29,size=count)
    lengths=np.stack((lengths,32-lengths),axis=-1).flatten()
    start=np.cumsum(lengths)-lengths;end=start+lengths-1
    gap=lengths-1
    a=rng.integers(0,gap);b=rng.integers(0,gap-1)
    b+=(b>=a)
    write=start[:,None]+np.sort(np.stack([a,b],axis=-1),axis=-1)
    x=np.ones((count*32,5),dtype=np.int16)
    x[:,0]=0;x[:,1]=2
    x[:,2]=rng.integers(8,40,len(x));x[:,4]=rng.integers(72,88,len(x))
    for col,offset,card in ((2,8,32),(4,72,16)):
        x[write[:,1],col]=offset+(x[write[:,0],col]-offset+rng.integers(1,card,n))%card
    x[write,1]=3
    x[end,1]=4
    k=np.ones(len(x),dtype=np.float32);k[start]=0.
    return rng,x,k,start,write,end
def batch(step,source):
    rng,double,k,start,w,q=draw(step,source)
    # No deterministic alternation. Sample the two queries independently for every episode.
    chosen=rng.integers(0,2,len(q))
    row=np.arange(len(q))
    double[q,2:]=double[w[row,chosen],2:]
    single=double.copy()
    single[w[row,1-chosen],1]=2
    return ((single,k),(double,k))
def audit():
    counts=np.zeros((25,2),int)
    for i in range(512):
        (a,k),(b,k2)=batch(i,0)
        assert np.array_equal(k,k2) and k[0]==k[128]==0
        assert np.sum(a!=b)==16 and np.all((a!=b).sum(0)==[0,16,0,0,0])
        starts=np.flatnonzero(k==0);qs=np.flatnonzero(b[:,1]==4)
        assert len(starts)==len(qs)==16 and (qs==np.r_[starts[1:],256]-1).all()
        for start,q in zip(starts,qs):
            w=np.flatnonzero(b[start:q,1]==3)+start
            assert len(w)==2 and b[w[0],2]!=b[w[1],2] and b[w[0],4]!=b[w[1],4]
            target,=np.flatnonzero(b[w,2]==b[q,2])
            assert b[q,4]==b[w[target],4] and a[w[target],1]==3 and a[w[1-target],1]==2
            counts[q-start-3,target]+=1
    assert counts.min()>0 and abs(counts[:,0].mean()/counts.mean() - 1)<.05
    return dict(episodes=int(counts.sum()),by_length=counts.tolist())
