from model import *
from endpoint import trials
from cases import sample

def pair_data(seed,topic,n):
    h,s,q,y=trials(seed,topic,n)
    # Independent further 64 distractors using the same four places.
    rng=np.random.default_rng([592889,seed,topic])
    pieces=[]
    for i in range(0,64,4):
        z=s[:,i:i+4].copy()
        for j in (1,2,3):
            z[:,:,j]=np.take_along_axis(z[:,:,j],rng.random((n,4)).argsort(1),axis=1)
        pieces.append(z)
    return h,np.concatenate([s]+pieces,axis=1),q,y

def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.long)

@torch.no_grad()
def assess(seed,p,w,path,small=False):
    n=8 if small else 192
    k=kernel(W,'cuda')
    scores={}
    raw={}
    def advance_trace(data,st=None):
        b=len(data)
        if st is None:st=torch.zeros(L,M,b,3,H,device='cuda')
        keep=torch.ones((M,b),device='cuda',dtype=torch.bool)
        data=tensor(data)
        for j in range(0,data.size(1),W):
            _,st=chunk(p,data[:,j:j+W],w,st,keep,k)
        return st
    def paired(prefix,h,s,q,y,delays):
        b=len(q)
        assert np.array_equal(y[0],y[1,:,::-1])
        st=advance_trace(h.reshape(2*b,64,4))
        def query(state):
            query=tensor(q).repeat(2,1,1).flatten(0,1).expand(M,-1,-1)
            logits=online(p,query,w,state.repeat_interleave(2,dim=2),read=True)
            assert torch.isfinite(logits).all()
            return logits.argmax(-1).view(M,2,b,2).cpu().numpy()
        blank=query(torch.zeros_like(st))
        assert np.array_equal(blank[:,0],blank[:,1])
        d0=0
        raw[prefix+'_y']=y
        for d in delays:
            if d>d0:st=advance_trace(np.tile(s[:,d0:d],(2,1,1)),st)
            pred=query(st)
            if d==32:
                flip=query(st.roll(b,2))
                assert np.array_equal(flip,pred[:,::-1])
            raw[prefix+'_'+str(d)]=pred.astype('int16')
            d0=d
    for topic in range(3):
        paired('p'+str(topic),*pair_data(seed,topic,n),(0,16,32,64,128))
    parts=sample(seed)
    for j in range(3):
        sl=slice(j*192,j*192+n)
        h,y,q,s=parts
        paired('n'+str(j),h[:,sl],s[sl],q[sl],y[:,sl],(32,))
    for prefix,ds in [('p',(0,16,32,64,128)),('n',(32,))]:
        for d in ds:
            y=np.concatenate([raw[prefix+str(j)+'_y'] for j in range(3)],axis=1)
            pred=np.concatenate([raw[prefix+str(j)+'_'+str(d)] for j in range(3)],axis=2)
            right=(pred==y).mean((1,2,3))*100
            wrong=(pred==y[:,:,::-1]).mean((1,2,3))*100
            key=prefix+str(d)
            scores[key]=(right-wrong).tolist()
            scores[key+'hit']=right.tolist()
            scores[key+'wrong']=wrong.tolist()
    # Ordinary unseen continuations. No engineered delay or label supplied to the network.
    x=documents([678232,seed],1,144,n)[0]
    state=advance_trace(x[:,:128,:4])
    target=tensor(x[:,128:])
    for tag,retain in [('carry',True),('clear',False)]:
        logits,_=chunk(p,target[:,:,:4],w,state,torch.full((M,n),retain,device='cuda'),k)
        acc=(logits.argmax(-1)==target[None,:,:,1:]).float()*100
        scores[tag+'_place']=acc[:,:,0,2].mean(1).tolist()
        scores[tag+'_name']=acc[:,:,0,0].mean(1).tolist()
        scores[tag+'_recover']=acc[:,:,1:,2].mean((1,2)).tolist()
        loss=-logits.log_softmax(-1).gather(-1,target[None,:,:,1:,None].expand(M,-1,-1,-1,-1)).squeeze(-1)
        scores[tag+'_nll']=loss[:,:,0,2].mean(1).tolist()
    assert all(np.isfinite(v).all() for v in scores.values())
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,**raw,w=w.cpu().numpy())
    tmp.replace(path.with_suffix('.npz'))
    record(dict(seed=seed,arms=ARMS,n=n,metrics=scores),path)
    return scores
