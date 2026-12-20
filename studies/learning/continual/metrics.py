from obs_stats import *
def stats(o):
    assert len(o['rows'])==56 and len(o['lens'])==8 and len(o['coupling'])==316
    assert sum(o['lens'])==1264
    assert all(sha(f)==v for f,v in o['code'].items())
    by=[]
    for j in range(1,8):
        a=o['rows'][j*7:j*7+7]
        assert all(r[0]==j for r in a)
        ts=np.array([r[1] for r in a])
        assert list(ts)==[0,4,8,16,32,64,o['lens'][j]]
        m=np.array([r[2] for r in a])
        def auc(x):return np.dot(np.diff(ts),(x[1:]+x[:-1])*.5)/ts[-1]
        old=m[:,:j].mean(1)
        new=m[:,j]
        by.append(dict(new=auc(new[:,0]),old=auc(old[:,0]),newacc=auc(new[:,1]),oldacc=auc(old[:,1]),drop=old[0,1]-old[:,1].min(),end=new[-1,1]))
    z={k:np.mean([r[k] for r in by]) for k in by[0]}
    return dict(joint=.5*(z['new']+z['old']),**z,terminal=np.mean(o['terminal'],0)[1],wrong=np.mean(o['wrong'],0)[1],wrongq=np.mean(o['wrongq'],0)[1],seconds=o['seconds'],coupling=np.mean(o['coupling']))
def collect(prefix):
    return [dict(seed=r['seed'],tag=r['tag'],**stats(r)) for r in (load(f) for f in sorted(Path('.').glob(prefix+'_*.json')) if f.stem.split('_')[1].isdigit())]
def summarize(prefix,rows):
    write(prefix+'_seeds',rows)
    means=[]
    for tag in sorted(set(r['tag'] for r in rows)):
        a=[r for r in rows if r['tag']==tag]
        means.append(dict(tag=tag,n=len(a),**{k:np.mean([r[k] for r in a]) for k in list(a[0])[2:]}))
    means.sort(key=lambda x:x['joint'])
    write(prefix+'_means',means)
    for r in means:print(r['tag'],*[round(float(v),4) for v in list(r.values())[1:]])
    return means
if __name__=='__main__':summarize('dev',collect('dev'))
