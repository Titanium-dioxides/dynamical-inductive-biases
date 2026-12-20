from analyze import *
def identify(a,keys,skip=0):
    # Frequency among the top 64 per layer, per episode.
    rates=bits(a).reshape(2,8,32,-1)[:,:,skip:].mean(2)
    c=rates-rates.mean(1,keepdims=True)
    c=c/np.maximum(1.e-12,np.linalg.norm(c,axis=2,keepdims=True))
    sim=c[1]@c[0].T
    match=keys[1,:,None]==keys[0,None,:]
    return match[np.arange(8),sim.argmax(1)].mean(),sim[match].mean()-sim[~match].mean()
def report():
    rows=[];spec=read('revisit_lock.json')
    for p,h in spec['hashes'].items():assert sha(p)==h
    start={};inputs={}
    for s,t in sum(spec['jobs'],[]):
        z=np.load(f'revisit_{s}_{t}.npz')
        assert z['lock']==sha('revisit_lock.json') and z['tag']==t and z['seed']==s
        assert np.array_equal(start.setdefault(s,z['loss'][:W]),z['loss'][:W])
        assert str(z['data'])==inputs.setdefault(s,str(z['data']))
        assert z['norm_error']<2.e-5
        y=z['labels'][::32].reshape(2,8)
        assert np.array_equal(np.sort(y,axis=1),np.tile(np.arange(8),(2,1)))
        p=z['points'];q=y[1];pos=np.argsort(y[0])[q]
        end=p[(pos+1)*4,q]
        revisit=p[32+np.arange(8)*4,q]
        learned=p[33+np.arange(8)*4,q]
        out=metrics(z)
        acc,sep=identify(z['hot'][:,1],y)
        acc8,sep8=identify(z['hot'][:,1],y,8)
        raw,rawsep=identify(z['hot'][:,0],y)
        rows.append(dict(seed=s,tag=t,acc=acc,sep=sep,acc8=acc8,sep8=sep8,raw=raw,rawsep=rawsep,
                         forget=(revisit-end).mean(),depart=end.mean(),back=revisit.mean(),learn8=(learned-revisit).mean(),after8=learned.mean(),
                         **{k:out[k] for k in ['auc','terminal','reuse','reuse8','held','held256','align']}))
    save('revisit_seeds',rows)
    tags=['zero','multi','agree','velocity'];means=[];pairs=[]
    def arr(tag,k):
        a=sorted((r['seed'],r[k]) for r in rows if r['tag']==tag)
        assert len(a)==16 and len(set(s for s,v in a))==16
        return np.array([v for s,v in a])
    for t in tags:
        m=dict(tag=t)
        for k in list(rows[0])[2:]:
            a=arr(t,k)
            m[k]=a.mean()
            if t!='zero':pairs.append(dict(method=t,metric=k,**ci(a-arr('zero',k))))
        means.append(m)
        print(t,*[round(float(v),6) for v in list(m.values())[1:]])
    save('revisit_means',means);save('revisit_pairs',pairs)
if __name__=='__main__':report()
