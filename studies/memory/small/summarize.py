"""Aggregate paired frozen decisions by training seed. Requires NumPy and SciPy."""
from pathlib import Path
from itertools import product
import csv,sys
import numpy as np
from scipy.stats import t as student
from endpoint import PRIMARY,DELAYS,advantage,score_seed
ROOT=Path('runs')
ARMS=('A','E','S','ROT','SHE','REF','MIX')
STEPS=[0,16384,32768,49152,65536,90112,98304,99328,102400,114688,131072]
def files(age,mode='native',kind='paired'):
    return [ROOT/str(i)/f'{age}_{mode}_{kind}.npz' for i in range(2)]
def load(f):
    with np.load(f,allow_pickle=False) as z:return dict(z)
def write(file,rows):
    if not rows:return
    with open(file+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_test(fs,age,mode,kind):
    details=[]; summary=[]
    arms=ARMS if age>16384 else ['shared']
    for part,file in enumerate(fs):
        z=load(file)
        ds=z['ds'].tolist()
        label=z['label']
        pred=z['pred']
        margin=z['margin']
        assert z['seeds'].tolist()==list(range(94101+part*4,94105+part*4))
        assert np.array_equal(label[:,0],label[:,1,: ,::-1])
        assert (label[:,:,:,0]!=label[:,:,:,1]).all()
        assert np.isfinite(margin).all()
        n=192 if kind=='natural' else 384
        assert pred.shape==margin.shape==(4,len(arms),len(ds),2,3*n,2)
        if kind=='paired':assert ds==list(DELAYS)
        hit=pred==label[:,None,None]
        other=pred==label[:,None,None,:,:,::-1]
        for i,seed in enumerate(z['seeds']):
            for j,arm in enumerate(arms):
                base=dict(seed=int(seed),arm=arm,step=age,mode=mode,test=kind)
                scores={}
                for k,delay in enumerate(ds):
                    for topic in range(3):
                        sl=slice(topic*n,(topic+1)*n)
                        own=hit[i,j,k,:,sl,:]
                        wrong=other[i,j,k,:,sl,:]
                        d=own.mean()-wrong.mean()
                        scores[topic,delay]=d
                        assert abs(d-advantage(pred[i,j,k,:,sl,:],label[i,:,sl,:]))<1e-10
                        details.append(dict(**base,delay=delay,topic=topic,correct=own.mean(),
                            wrong=wrong.mean(),D_pp=100*d,both_people_worlds=own.all((0,2)).mean(),
                            margin=margin[i,j,k,:,sl,:].mean()))
                ii=[ds.index(d) for d in PRIMARY]
                summary.append(dict(**base,Y=score_seed(scores),
                    own=hit[i,j,ii].mean(),wrong=other[i,j,ii].mean(),
                    margin=margin[i,j,ii].mean(),
                    **{'D'+str(d):100*np.mean([scores[k,d] for k in range(3)])
                    if d in ds else '' for d in DELAYS}))
    return details,summary

def test(d):
    n=len(d)
    assert n==8
    avg=d.mean()
    half=student.ppf(.975,n-1)*d.std(ddof=1)/n**.5
    perms=np.array(list(product((-1.,1.),repeat=n)))
    p=np.mean(np.abs(perms@d/n)>=abs(avg)-1e-10)
    return dict(diff=avg,lower=avg-half,upper=avg+half,wins=int((d>1.e-10).sum()),
                ties=int((np.abs(d)<=1.e-10).sum()),p_exact=p)

def comparisons(rows):
    out=[]
    for step,mode,kind in dict.fromkeys((r['step'],r['mode'],r['test']) for r in rows):
        if step<=16384:continue
        chunk=[r for r in rows if (r['step'],r['mode'],r['test'])==(step,mode,kind)]
        def vals(x):return np.array([r['Y'] for r in chunk if r['arm']==x])
        sub=[]
        for a,b in [('A','E'),('A','S'),('S','E')]+[(op,'E') for op in ARMS[3:]]:
            x,y=vals(a),vals(b)
            sub.append(dict(step=step,mode=mode,test=kind,contrast=a+'-'+b,
                left=x.mean(),right=y.mean(),**test(x-y),holm_ops=''))
        prev=0.
        for j,row in enumerate(sorted(sub[3:],key=lambda r:r['p_exact'])):
            prev=max(prev,min(1.,(4-j)*row['p_exact']))
            row['holm_ops']=prev
        out+=sub
    return out

def probes():
    tests=[]; contrasts=[]
    for age in (32768,65536,90112,98304,131072):
        fs=[ROOT/str(i)/f'probe_{age}.npz' for i in range(2)]
        if not all(f.exists() for f in fs):continue
        data=[load(f) for f in fs]
        arrays=lambda k:np.concatenate([v[k] for v in data])
        reuse=arrays('reuse').mean(2)
        grad=arrays('grad').mean(2)
        swaps=arrays('swaps')
        assert swaps.shape==(8,7,4,7,3)
        # delay x 7 interventions x 3 tested topics. Subtract matched control damage.
        damage=(swaps[:,:,:,4:,:]-swaps[:,:,:,1:4,:])*100
        diag=np.trace(damage,axis1=-2,axis2=-1)
        sel=(diag/3-(damage.sum((-2,-1))-diag)/6)
        for i,seed in enumerate(range(94101,94109)):
            for j,arm in enumerate(ARMS):
                tests.append(dict(seed=seed,arm=arm,step=age,pre_jaccard=reuse[i,j,0],
                    post_jaccard=reuse[i,j,1],topic_grad_cos=grad[i,j,:3].mean(),
                    cut_cos=grad[i,j,3],relative_grad_change=grad[i,j,4],grad_weight=grad[i,j,5],
                    selectivity_pp=sel[i,j,1:].mean(),immediate_selectivity_pp=sel[i,j,0]))
        for j,arm in enumerate(ARMS):
            if arm=='E':continue
            delta=sel[:,j,1:].mean(1)-sel[:,1,1:].mean(1)
            contrasts.append(dict(step=age,contrast=arm+'-E',**test(delta)))
    write('mechanisms',tests)
    write('selectivity',contrasts)
    return tests

def training():
    tracks=[]; adaptive=[]
    for i in range(2):
        for phase,lo,hi in [(0,0,16384),(1,16384,98304),(2,98304,131072)]:
            f=ROOT/str(i)/f'progress_{phase}.npz'
            if not f.exists():continue
            z=load(f)
            x=z['train']
            assert np.isfinite(x).all() and x.shape[0]<=(hi-lo)//256
            names=ARMS if phase else ['shared']
            x=x.reshape(len(x),4,len(names),7)
            for j,seed in enumerate(range(94101+i*4,94105+i*4)):
                for k,name in enumerate(names):
                    for l,v in enumerate(x[:,j,k]):
                        tracks.append(dict(seed=seed,arm=name,step=lo+256*(l+1),
                            loss=v[0],place=v[1],grad=v[2],gain_rms=v[3],
                            gain50=v[4],gain95=v[5],gain99=v[6]))
                if phase==1:
                    for l,a in enumerate(z['mixing'][:,j]):
                        for layer,b in enumerate(a):
                            adaptive.append(dict(seed=seed,step=lo+(l+1)*1024,layer=layer,
                                sim=b[0],enabled=int(b[1]),fast=b[2],middle=b[3],slow=b[4]))
    write('learning',tracks);write('adaptive',adaptive)
    return adaptive

if __name__=='__main__':
    final='--final' in sys.argv
    details=[];summary=[]
    for age in STEPS:
        combos=[('native','paired')]
        if age==90112:combos.append(('equal','paired'))
        if age in (90112,131072):combos.extend(('native',k) for k in ('natural','clean','stagger'))
        if age==90112:combos.append(('equal','natural'))
        if age==98304:combos.append(('native','natural'))
        for mode,kind in combos:
            fs=files(age,mode,kind)
            if not all(f.exists() for f in fs):
                if final:raise RuntimeError(fs)
                continue
            full,rows=read_test(fs,age,mode,kind)
            details+=full;summary+=rows
            print(age,mode,kind,'Y',np.round([np.mean([r['Y'] for r in rows if r['arm']==a])
                for a in dict.fromkeys(r['arm'] for r in rows)],3))
    write('by_topic',details);write('by_seed',summary)
    comp=comparisons(summary)
    write('paired',comp)
    mm=probes()
    adapt=training()
    if adapt:print('adaptive updates',sum(r['enabled'] for r in adapt))
    if final:
        assert len(adapt)==8*80*3 and len(mm)==8*7*5
        assert all((ROOT/str(i)/f'done_{t}').exists() for i in range(2) for t in range(3))
        print('final checks passed')
