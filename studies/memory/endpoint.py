"""Prospective paired-history endpoint. Uses cycle/stories.py token IDs, NumPy only."""
import numpy as np

DELAYS = (0, 2, 4, 8, 16, 32, 64)
PRIMARY = (4, 8, 16)

def trials(seed, topic, n=384):
    """Return histories [2,n,64,4], common suffix, queries [n,2,3] and separate labels.

    Each group of four final target statements cycles the two people through
    both places. Histories have the very same bag of sentences.
    """
    assert topic in (0,1,2)
    rng = np.random.default_rng([327919, seed, topic])
    ids = rng.random((n,16)).argsort(1)[:,:2]+1
    places = rng.random((n,16)).argsort(1)[:,:4]+23
    row = np.arange(n)
    # Ordinary prelude, generated independently of the controlled swap.
    facts = rng.integers(0,16,(n,6))
    x = np.zeros((n,64,4),np.int16)
    for j in range(60):
        key = rng.integers(0,6,n)
        change = rng.random(n)<np.array([.48,.12,.01])[key%3]
        facts[row,key]=(facts[row,key]+change*rng.integers(1,16,n))%16
        x[:,j,1]=ids[row,key//3]
        x[:,j,2]=17+2*(key%3)+rng.integers(0,2,n)
        x[:,j,3]=23+facts[row,key]
    hist=np.stack([x,x])
    verb=17+2*topic+rng.integers(0,2,n)
    for j in range(4):
        who=j%2
        hist[:,:,60+j,1]=ids[:,who]
        hist[:,:,60+j,2]=verb
        for world in range(2):
            hist[world,:,60+j,3]=places[:,who^(j//2)^world]
    suffix=np.zeros((n,64,4),np.int16)
    for j in range(0,64,4):
        # Independently randomized assignments prevent suffix person/location cues.
        sl=slice(j,j+4)
        suffix[:,sl,1]=ids[row[:,None],rng.random((n,4)).argsort(1)%2]
        suffix[:,sl,2]=17+2*((topic+1+rng.random((n,4)).argsort(1)%2)%3)+rng.integers(0,2,(n,4))
        suffix[:,sl,3]=places[row[:,None],rng.random((n,4)).argsort(1)]
    query=np.zeros((n,2,3),np.int16)
    query[:,:,1]=ids
    query[:,:,2]=17+2*topic+(1-(verb-17-2*topic))[:,None]
    labels=hist[:,:,-2:,3].copy()
    return hist,suffix,query,labels

def advantage(pred,labels):
    """Mean signed top-1 accuracy. Predictions are absolute token IDs, shape [2,n,2]."""
    pred=np.asarray(pred)
    assert pred.shape==labels.shape and np.array_equal(labels[0],labels[1,:,::-1])
    assert (labels[:,:,0]!=labels[:,:,1]).all()
    return float((pred==labels).mean()-(pred==labels[:,:,::-1]).mean())

def score_seed(values):
    """One paired-comparison input per arm per training seed, in percentage points."""
    return 100*np.mean([values[topic,d] for topic in range(3) for d in PRIMARY])

def check():
    for topic in range(3):
        h,s,q,y=trials(94001,topic)
        assert np.array_equal(h[0,:,:60],h[1,:,:60])
        assert np.array_equal(h[0,:,60:],h[1][:,[62,63,60,61]])
        assert np.array_equal(h[0,:,:,:3],h[1,:,:,:3])
        assert ((q[:,:,2]-17)//2==topic).all()
        assert (q[:,:,2]!=h[0,:,-2:,2]).all()
        assert ((s[:,:,2]-17)//2!=topic).all()
        chunks=s[:,:,3].reshape(len(s),16,4)
        for label in y[0].T:
            assert ((chunks==label[:,None,None]).sum(-1)==1).all()
        assert advantage(y,y)==1 and advantage(y[::-1],y)==-1
        assert advantage(np.broadcast_to(y[0],y.shape),y)==0
        assert advantage(np.zeros_like(y),y)==0
    print("Three topics passed paired, suffix, query and scoring checks. Synthetic fixtures only.")

if __name__=="__main__":
    check()
