import csv
from streams import *
def save(f,rows):
    with open(f+'.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ci(x):
    n=len(x)
    h=x.std(ddof=1)/np.sqrt(n)*{12:2.200985,16:2.13145,8:2.364624}[n]
    return dict(delta=x.mean(),lo=x.mean()-h,hi=x.mean()+h,lower=int((x<0).sum()))
def bits(a):
    mask=np.zeros((*a.shape[:-1],512),dtype=bool)
    np.put_along_axis(mask,a,True,axis=-1)
    return mask
def overlap(a,b):return (a&b).sum(-1).mean(-1)/64
def metrics(z):
    loss=z['loss']
    p=z['points']
    assert p.shape==(65,8) and np.isfinite(p).all()
    paths=bits(z['paths'])
    h=bits(z['hot']);pre=h[:,0];post=h[:,1]
    ex=bits(z['exposure'])
    align=z['align'].mean(-1).reshape(16,32)
    # lagged reuse of the top 64 updated FFN channels
    eq=overlap(post[1:],post[:-1])
    exposure=overlap(ex[1:],ex[:-1])
    reuse8=overlap(post[8:],post[:-8])
    recurring=overlap(post[256:],post[:-256])
    live=overlap(paths[1:],paths[:-1]).mean()
    retention=overlap(paths[32:],paths[:-32]).mean()
    inside=np.arange(1,len(post))%32!=0
    t=dict(auc=((p[1:]+p[:-1])/2).mean(),terminal=z['terminal'].mean(),last=p[-1].mean(),online=loss[W:].mean(),
           reuse=eq.mean(),reuse8=reuse8.mean(),recurrence=recurring.mean(),switch=eq[~inside].mean(),interior=eq[inside].mean(),
           activation=exposure.mean(),held=live,held256=retention,align=align.mean(),start_gate=align[1:,:4].mean(),last_gate=align[1:,-4:].mean(),
           raw_overlap=overlap(post,pre).mean(),seconds=float(z['seconds']),max_error=float(z['norm_error']))
    if str(z['order'])=='local':
        labs=z['labels'][::32]
        assert np.array_equal(labs[:8],labs[8:])
        starts=np.arange(0,64,4);idx=starts[:,None]+np.arange(5)
        in_topic=p[idx,labs[:,None]]
        out_topic=(p[idx].sum(-1)-in_topic)/7
        t.update(current=((in_topic[:,1:]+in_topic[:,:-1])/2).mean(),first8=(in_topic[:,1]-in_topic[:,0]).mean(),
            learn32=(in_topic[:,-1]-in_topic[:,0]).mean(),others32=(out_topic[:,-1]-out_topic[:,0]).mean(),
            revisit=(in_topic[8:,0]-in_topic[:8,-1]).mean(),return32=in_topic[8:,-1].mean(),
            held_current=overlap(paths[starts,labs],paths[starts+4,labs]).mean())
    return t
def evaluate(base='run',lock='lock.json',focus='multi'):
    spec=read(lock)
    for f,h in spec['hashes'].items():assert sha(f)==h,f
    rows={};means=[];pairs=[];initial={};datasets={};warm={}
    for s,o,tag in sum(spec['jobs'],[]):
        z=np.load(f'{base}_{s}_{o}_{tag}.npz')
        assert int(z['seed'])==s and str(z['order'])==o and str(z['tag'])==tag
        assert str(z['lock'])==sha(lock)
        assert int(z['params'])==1325824 and z['norm_error']<2e-5
        assert np.array_equal(z['points'][0],initial.setdefault(s,z['points'][0]))
        assert np.array_equal(z['loss'][:W],warm.setdefault(s,z['loss'][:W]))
        assert str(z['data'])==datasets.setdefault((s,o),str(z['data']))
        rows[s,o,tag]=metrics(z)
    seeds=sorted(initial)
    tags=sorted(set(k[2] for k in rows))
    def arr(order,tag,field):
        return np.array([rows[s,order,tag][field] for s in seeds])
    for o in ('local','mixed'):
        rr=[dict(seed=s,tag=tag,**rows[s,o,tag]) for s in seeds for tag in tags]
        save(base+'_'+o+'_seeds',rr)
        keys=list(rr[0])[2:]
        means=[dict(tag=tag,**{k:arr(o,tag,k).mean() for k in keys}) for tag in tags]
        save(base+'_'+o,means)
        for m in means:print(o,m['tag'],*[round(float(m[k]),6) for k in ['auc','terminal','reuse','reuse8','held','align','seconds']])
        for tag in tags:
            if tag==focus:continue
            for k in keys:
                a=arr(o,focus,k);b=arr(o,tag,k)
                pairs.append(dict(order=o,focus=focus,control=tag,metric=k,**ci(a-b)))
                if k in ('auc','terminal','reuse','held'):
                    if o=='local':
                        d=a-b-arr('mixed',focus,k)+arr('mixed',tag,k)
                        pairs.append(dict(order='interaction',focus=focus,control=tag,metric=k,**ci(d)))
    save(base+'_paired',pairs)
    for r in pairs:
        if r['control']=='zero' and r['metric'] in ('auc','terminal','reuse','held'):print(r)
if __name__=='__main__':evaluate()
