"""Seed-level analysis. Requires NumPy and SciPy, no GPU."""
from pathlib import Path
from functools import lru_cache
import csv,sys
import numpy as np
from scipy.stats import t
from endpoint import DELAYS,PRIMARY
ARMS=['A','E','S','R','P','Z','F']
def read(f):
    with open(f,newline='') as h:return list(csv.DictReader(h))
def write(f,rows):
    if not rows:return
    with open(f,'w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
@lru_cache(None)
def signs(n):return 2*((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(float)-1
def test(x):
    x=np.asarray(x,dtype=float)
    n=len(x)
    assert n<=16 and np.isfinite(x).all()
    avg=x.mean()
    h=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
    p=np.mean(np.abs(signs(n)@x)>=abs(x.sum())-1.e-9)
    return dict(n=n,mean=avg,lo=avg-h,hi=avg+h,wins=int((x>1e-9).sum()),ties=int((abs(x)<1e-9).sum()),p=p)
def holm(rows):
    prev=0.
    for k,r in enumerate(sorted(rows,key=lambda r:r['p'])):
        prev=max(prev,min(1.,(len(rows)-k)*r['p']))
        r['holm']=prev
def metrics(file):
    with np.load(file) as z:
        pred=z['pred']
        y=z['label']
        ids=z['arms'].tolist()
        ds=z['ds'].tolist()
        assert pred.shape==(len(ids),len(ds),*y.shape)
        assert np.array_equal(y[0],y[1,:,::-1])
        assert np.all(y[0,:,0]!=y[0,:,1])
        assert np.isfinite(z['margin']).all()
    own=pred==y
    wrong=pred==y[:,:,::-1]
    D=(own.astype(float)-wrong)*100
    ix=[ds.index(k) for k in PRIMARY]
    for i,arm in enumerate(ids):
        r=dict(arm=arm,Y=D[i,ix].mean(),correct=own[i,ix].mean(),other=wrong[i,ix].mean(),
               allfour=own[i,ix].all((1,3)).mean())
        for j,d in enumerate(ds):
            r['D'+str(d)]=D[i,j].mean()
        for k,key in enumerate(('visit','work','home')):
            r[key]=D[i,ix].reshape(3,2,3,-1,2)[:,:,k].mean()
        yield r
def mechanism(file):
    with np.load(file) as z:
        a=dict(z)
    assert a['sel'].shape==(2,2,6,3,384)
    assert (a['sel'].sum(-1)==20).all()
    assert not (a['sel'][0]&a['sel'][1]).any()
    def sel(swaps):
        # average complement of the diagonal and subtract it from mean diagonal
        damage=(swaps[:,:,4:,:]-swaps[:,:,1:4,:])*100
        diag=np.trace(damage,axis1=-2,axis2=-1)
        return diag/3-(damage.sum((-2,-1))-diag)/6
    score=sel(a['swaps'])
    for i,arm in enumerate(('A','E')):
        yield dict(arm=arm,selectivity=score[i,1:].mean(),immediate=score[i,0],
            oldmask=sel(a['earlier'])[i,1:].mean() if 'earlier' in a else '',
            pre=a['reuse'][i,:,0].mean(),post=a['reuse'][i,:,1].mean(),
            cos=a['grad'][i,:,:3].mean(),grad=a['grad'][i,:,4].mean())
def layer_metrics(x):
    return dict(gap=x[-1]-x[0],slope=np.polyfit(np.linspace(0,1,len(x)),x,1)[0],
                sd=x.std(),**{f'L{i+1}':val for i,val in enumerate(x)})
def collect(root,tag):
    series=[];probes=[];layers=[];clocks=[]
    for f in sorted((root/'eval').glob(f'{tag}_*.npz')):
        if f.name.endswith('temp.npz'):continue
        _,age,mode,*kind=f.stem.split('_')
        keys=dict(seed=int(root.name),tag=tag,step=int(age))
        if mode=='weights':continue
        if mode=='probe':
            for r in mechanism(f):probes.append(dict(**keys,**r))
        else:
            for r in metrics(f):series.append(dict(**keys,mode=mode,kind=kind[0],**r))
    if tag=='main':
        f=root/'eval'/'clock.npz'
        if f.exists():
            with np.load(f) as z:
                for i,name in enumerate(z['conditions']):
                    for j,task in enumerate(z['tasks']):
                        clocks.append(dict(seed=int(root.name),condition=name,task=task,
                            early=z['score'][i,j,0],late=z['score'][i,j,1]))
    phase=1 if tag=='main' else 3
    offset=16384 if phase==1 else 90112
    track=root/f'train_{phase}.npz'
    if track.exists():
        with np.load(track) as z:
            for j,a in enumerate(z['mixing']):
                step=offset+1024*(j+1)
                if step>offset+ (73728 if phase==1 else 65536):break
                layers.append(dict(seed=int(root.name),tag=tag,step=step,enabled=int(a[:,1].sum()),
                                   **layer_metrics(a[:,4])))
    return series,probes,layers,clocks
def aggregate(final):
    scores=[];probes=[];layers=[];clocks=[]
    for seed in range(94101,94117):
        for tag in (['main','long'] if seed<=94108 else ['main']):
            root=Path('runs')/str(seed)
            for buf,vals in zip((scores,probes,layers,clocks),collect(root,tag)):
                buf.extend(vals)
    for name,data in [('scores',scores),('mechanism',probes),('layers',layers),('clocks',clocks)]:
        write(name+'.csv',data)
    if final:
        assert len(clocks)==16*15 and len(probes)==(16*5+8*4)*2
        assert len(layers)==16*72+8*64
    if not scores:return
    def values(rows,key,**q):
        subset=[r for r in rows if all(r[k]==v for k,v in q.items())]
        return np.array([r[key] for r in sorted(subset,key=lambda r:r['seed'])])
    contrasts=[]
    for tag,age,mode,kind in sorted({(r['tag'],r['step'],r['mode'],r['kind']) for r in scores}):
        kw=dict(tag=tag,step=age,mode=mode,kind=kind)
        col=lambda a:values(scores,'Y',**kw,arm=a)
        y=col('E')
        if not len(y):continue
        for arm in ARMS:
            u=col(arm)
            if arm=='E' or not len(u):continue
            assert len(u)==len(y)
            contrasts.append(dict(**kw,contrast=arm+'-E',left=u.mean(),right=y.mean(),**test(u-y)))
    write('contrasts.csv',contrasts)
    for r in contrasts:
        if r['step'] in (131072,196608) and r['contrast']=='A-E' and r['kind']=='paired':
            print('Y',r)
    if not final:return
    paired=read('reference/mechanisms.csv')
    small=read('reference/adaptive.csv')
    ref=[];comparisons=[]
    def effect(tag,age,field='selectivity'):
        args=dict(tag=tag,step=age)
        return values(probes,field,**args,arm='A')-values(probes,field,**args,arm='E')
    for seed in range(94101,94109):
        x=np.array([float(r['slow']) for r in small if int(r['seed'])==seed and int(r['step'])==90112])
        assert len(x)==3
        a,b=[float(next(r['selectivity_pp'] for r in paired if int(r['seed'])==seed and int(r['step'])==131072 and r['arm']==arm)) for arm in ('A','E')]
        ref.append([x[2]-x[0],a-b])
    baseline=np.array(ref).T
    ordinary=[values(layers,'gap',tag='main',step=90112),effect('main',131072)]
    extended=[values(layers,'gap',tag='long',step=155648),effect('long',196608)]
    for i,key in enumerate(('depth_gap','selectivity_effect')):
        assert len(ordinary[i])==16 and len(extended[i])==8
        z=ordinary[i][:8]
        for name,u,v in [('scale',z,baseline[i]),('duration',extended[i],z)]:
            comparisons.append(dict(test=key,change=name,left=u.mean(),right=v.mean(),**test(u-v)))
    holm(comparisons)
    write('hypotheses.csv',comparisons)
    print('Mechanism tests',comparisons)
    checks=[]
    for tag,step,n in [('main',131072,16),('long',196608,8)]:
        for kind,d in [('paired',32),('paired',64),('natural',32)]:
            x=values(scores,'D'+str(d),tag=tag,step=step,mode='native',arm='A',kind=kind)
            assert len(x)==n
            t1=test(x)
            passed=int(t1['mean']>=2 and t1['lo']>0 and t1['wins']>=.75*n)
            checks.append(dict(tag=tag,kind=kind,d=d,passed=passed,**t1))
    write('stability.csv',checks)
    print('Stable memory across all criteria:',all(r['passed'] for r in checks))
    print('End A-E selectivity',test(ordinary[1]),test(extended[1]))
    print('Long fixed earlier mask',test(effect('long',196608,'oldmask')))
if __name__=='__main__':aggregate('--final' in sys.argv)
