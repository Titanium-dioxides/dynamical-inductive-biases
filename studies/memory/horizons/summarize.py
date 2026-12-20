"""Rebuild all primary metrics from saved per-question outputs on CPU."""
import csv, sys, json, hashlib
from pathlib import Path
from trials import *
from schedule import sha

METHODS=['plain','fast','mid','slow','equal','adaptive']
INTERVENTIONS=['base','reset','swap','roll','fast','mid','slow','L1','L2','L3']
conditions={'update':(2,3,4,5),'conflict':(2,3,4,5),'repeat':(4,5,6),'once':(4,5,6)}
intervals={'all':(0,96),'0-1':(0,2),'2-3':(2,4),'4-7':(4,8),'8-15':(8,16),'16-31':(16,32),'32+':(32,96)}
folder=Path('runs')

def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def interval(v):
    x=np.array(v,dtype=float)
    assert x.shape==(8,) and np.isfinite(x).all()
    half=2.364624251*x.std(ddof=1)/np.sqrt(8)
    return dict(mean=x.mean(),lo=x.mean()-half,hi=x.mean()+half,positive=int((x>0).sum()))

def summarize(name,rows,keys,metrics):
    save(name+'_seeds',rows)
    g={}
    for row in rows:
        key=tuple(row[k] for k in keys)
        g.setdefault(key,[]).append(row)
    out=[]
    for key,rr in g.items():
        assert [r['seed'] for r in rr]==SEEDS
        for metric in metrics:
            out.append(dict(**dict(zip(keys,key)),metric=metric,**interval([r[metric] for r in rr])))
    save(name,out)
    return g

def detail(seed,age,full=False):
    y=trials(seed)[-1]
    ns,kind,lag,old=natural(seed)
    with np.load(folder/f'pred_{seed}_{age}.npz') as z:
        assert z['seed']==seed and z['age']==age and np.array_equal(z['target'],y)
        assert np.isfinite(z['margin']).all()
        pred=z['pred']
        probes=z['probes']
        flow=z['natural']
        w=z['weights']
        assert np.allclose(w[1:].sum(-1),1) and not w[0].any()
        if full:
            ck=folder/f'net_{seed}_{age}.npz'
            assert str(z['source'])==sha(ck)
            with np.load(ck) as f:
                raw=b''.join(f[f'w{i}'].tobytes() for i in range(15))+f['weights'].tobytes()
                assert str(z['model'])==hashlib.sha256(raw).hexdigest()
                assert np.array_equal(f['weights'],w)
    assert pred.shape==(7,6,4,2,3*COUNT,2)
    assert np.array_equal(pred[:,0,:,0],pred[:,0,:,1])
    assert np.array_equal(pred[0,:,0],pred[0,:,1])
    groups=(7,6,4,2,3,COUNT,2)
    hit=(pred==y).reshape(groups)
    wrong=(pred==y[::-1]).reshape(groups)
    axes=(3,5,6)
    acc=hit.mean(axes)
    other=wrong.mean(axes)
    all4=hit.all((3,6)).mean(-1)
    D=acc-other
    assert not D[:,0].any()
    assert flow.shape==(6,len(ns),S) and ((flow>=0)&(flow<V)).all()
    info=dict(seed=seed,age=age)
    scores=[];real=[];effects=[];main=[]
    for mi,m in enumerate(METHODS):
        base=dict(**info,method=m)
        overview={}
        for ti,t in enumerate(TASKS):
            overview[t]=D[list(conditions[t]),mi,ti].mean()
            for ki,k in enumerate(KINDS):
                for di,j in enumerate(DELAYS):
                    ix=(di,mi,ti,ki)
                    scores.append(dict(**base,task=t,kind=k,delay=j,acc=acc[ix],other=other[ix],D=D[ix],all4=all4[ix]))
        overview['conflict_minus_update']=overview['conflict']-overview['update']
        overview['repeat_minus_once']=overview['repeat']-overview['once']
        for ki,k in enumerate(KINDS):
            for bucket,(l,h) in intervals.items():
                mask=(kind==ki)&(lag>=l)&(lag<h)
                assert mask.any()
                pr=flow[mi][mask]
                real.append(dict(**base,kind=k,bucket=bucket,count=mask.sum(),
                      last=(pr==old[mask]).mean(),nxt=(pr==ns[:,:,3][mask]).mean(),
                      changed=(old[mask]!=ns[:,:,3][mask]).mean()))
        valid=(old>=0)
        long=valid&(lag>=8)
        overview.update(last=(flow[mi][valid]==old[valid]).mean(),nxt=(flow[mi][valid]==ns[:,:,3][valid]).mean(),
                        long_last=(flow[mi][long]==old[long]).mean())
        main.append(dict(**base,**overview))
    if age==AGES[-1]:
        assert np.array_equal(probes[:,1,0],probes[:,1,1])
        assert np.array_equal(probes[:,2],probes[:,0,::-1])
        assert (probes[:,0]!=pred[:,-1,0]).mean()<1e-4
        match=(probes==y).astype(float)-(probes==y[::-1]).astype(float)
        d=match.reshape(7,10,2,3,COUNT,2).mean((2,4,5))
        for ii,tag in enumerate(INTERVENTIONS):
            for ki,k in enumerate(KINDS):
                for di,j in enumerate(DELAYS):
                    effects.append(dict(seed=seed,probe=tag,kind=k,delay=j,D=d[di,ii,ki],
                              impact=.5*(d[di,0,ki]-d[di,ii,ki])))
    mix=[dict(**info,layer=i+1,fast=r[0],mid=r[1],slow=r[2]) for i,r in enumerate(w[-1])]
    return scores,real,effects,main,mix

def verify(seed,full):
    done=json.loads((folder/f'done_{seed}.json').read_text())
    assert len(done)==6
    for file,h in done.items():
        if full or 'net_' not in file:assert sha(file)==h
    with np.load(folder/f'train_{seed}.npz') as z:
        assert np.isfinite(z['trace']).all()
        g=z['gates']
        assert not g[:5,:,1].any()
        assert np.isfinite(g).all() and np.allclose(g[:,:,2:5].sum(-1),1)
        for age in AGES:
            with np.load(folder/f'pred_{seed}_{age}.npz') as v:
                assert np.allclose(g[age//256-1,:,2:5],v['weights'][-1])
        if full:assert hashlib.sha256(corpus(seed,max(AGES)).tobytes()).hexdigest()==str(z['data'])

def main(full):
    plan=json.load(open('trainplan.json'))
    assert plan['seeds']==SEEDS and plan['ages']==AGES
    for f,h in plan['source'].items():assert sha(f)==h
    assert sha('protocol.md')==Path('protocol.sha256').read_text().split()[0]
    records=Path('predictions.sha256').read_text().splitlines()
    assert len(records)==len(SEEDS)*(len(AGES)+2)
    assert all(sha(f)==h for h,f in (row.split() for row in records))
    scores,real,effects,primary,mix=[],[],[],[],[]
    for seed in SEEDS:
        verify(seed,full)
        for age in AGES:
            for target,v in zip([scores,real,effects,primary,mix],detail(seed,age,full)):
                target.extend(v)
    summarize('trials',scores,['age','method','task','kind','delay'],['acc','other','D','all4'])
    summarize('stream',real,['age','method','kind','bucket'],['last','nxt','changed'])
    summarize('swaps',effects,['probe','kind','delay'],['D','impact'])
    summarize('layers',mix,['age','layer'],['fast','mid','slow'])
    measures=list(primary[0])[3:]
    g=summarize('summary',primary,['age','method'],measures)
    results=[]
    for metric in measures:
        def values(m,age=AGES[-1]):
            return np.array([r[metric] for r in g[age,m]])
        v=values('adaptive')
        tests=dict(absolute=v,growth=v-values('adaptive',24576))
        tests.update({m:v-values(m) for m in METHODS[1:-1]})
        for test,x in tests.items():
            results.append(dict(measure=metric,contrast=test,**interval(x)))
    save('contrasts',results)
    values={}
    for row in effects:
        if row['delay'] in (0,1,2,4):
            k=(row['probe'],row['kind'])
            values.setdefault(k,[]).append(row['impact'])
    table={k:np.array(v).reshape(8,4).mean(1) for k,v in values.items()}
    save('functional',[dict(probe=p,kind=k,**interval(v)) for (p,k),v in table.items()])
    div=[]
    for p,k in zip(['fast','mid','slow'],KINDS):
        for comp in ['fast','mid','slow']:
            if p!=comp:div.append(dict(kind=k,expected=p,other=comp,**interval(table[p,k]-table[comp,k])))
    save('specialization',div)
    print('verified',len(scores),'task cells;',len(real),'stream cells;',len(effects),'swap cells')
    print('specialization comparisons with positive lower bound',sum(x['lo']>0 for x in div),'of 6')

if __name__=='__main__':main('--full' in sys.argv)
