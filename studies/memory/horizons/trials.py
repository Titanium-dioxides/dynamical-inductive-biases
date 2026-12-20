from stories import *
COUNT=192
DELAYS=(0,1,2,4,8,16,32)
TASKS=['update','conflict','repeat','once']

def trials(seed,n=COUNT):
    # All three kinds share the very same actors and locations in a matched case.
    rng=np.random.default_rng(512+seed*709)
    ids=rng.random((n,16)).argsort(1)[:,:2]+N
    city=rng.random((n,16)).argsort(1)+O
    idx=np.arange(n)[:,None]
    variant=rng.integers(0,2,(n,2))
    def fillers(t):
        who=rng.integers(0,2,(n,t))
        typ=rng.integers(1,3,(n,t))
        form=rng.integers(0,2,(n,t))
        place=city[idx,rng.integers(2,16,(n,t))]
        return ids[idx,who],typ,form,place
    noise=fillers(32)
    space=fillers(12)
    swaps=rng.integers(0,2,n)
    rows=[]
    for kind in range(3):
        def sentence(data):
            who,k,f,c=data
            return np.stack((np.zeros_like(who),who,R+2*((k+kind)%3)+f,c),-1)
        suffix=sentence(noise)
        inter=sentence(space)
        hard=suffix.copy()
        hard[:,:2,3]=city[idx,swaps[:,None]^np.arange(2)]
        q=np.stack((np.zeros_like(ids),ids,R+2*kind+1-variant),-1)
        def segment(order):
            s=np.zeros((n,2,T),int)
            s[:,:,:2]=q[:,:,:2]
            s[:,:,2]=R+2*kind+variant
            s[:,:,3]=city[:,order:order+2] if order==0 else city[:,1::-1]
            return s
        first,last=segment(0),segment(1)
        worlds=np.stack([np.concatenate([first,last],1),np.concatenate([last,first],1)])
        latest=worlds[:,:,-2:]
        once=latest.copy()
        once[1]=once[1,:,::-1].copy()
        rep=[latest]
        for j in range(3):
            rep.extend([np.stack([inter[:,4*j:4*j+4]]*2),latest])
        y=latest[:,:,:,3]
        assert np.array_equal(y[0],y[1,:,::-1]) and (y[0]!=y[1]).all()
        assert np.array_equal(worlds[0][:,[2,3,0,1]],worlds[1])
        assert (q[:,:,2]!=latest[0,:,:,2]).all()
        assert np.array_equal(once[0,:,:,3],once[1,:,:,3])
        assert np.array_equal(np.sort(hard[:,:2,3]),np.sort(city[:,:2]))
        for a in (suffix,hard,inter):
            assert ((a[:,:,2]-R)//2!=kind).all()
        assert not (suffix[:,:,3,None]==city[:,None,:2]).any()
        assert not (inter[:,:,3,None]==city[:,None,:2]).any()
        rows.append((worlds,np.concatenate(rep,axis=2),once,suffix,hard,q,y))
    return tuple(np.concatenate(a,axis=1 if i in (0,1,2,6) else 0) for i,a in enumerate(zip(*rows)))

def natural(seed):
    x=corpus(seed+94721,128).reshape(-1,S,T+1).astype('int64')
    kind=(x[:,:,2]-R)//2
    key=3*(x[:,:,1]-N)+kind
    p=np.arange(len(x))
    prev=np.full((len(x),48),-999)
    old=np.full((len(x),48),-1)
    lag=np.empty_like(key)
    last=np.empty_like(key)
    for j in range(S):
        ix=(p,key[:,j])
        lag[:,j]=j-prev[ix]-1
        last[:,j]=old[ix]
        prev[ix]=j
        old[ix]=x[:,j,3]
    return x,kind,lag,last
