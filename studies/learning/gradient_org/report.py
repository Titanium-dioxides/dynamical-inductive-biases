"""Summary over model seeds. Collapse within-seed probes and checkpoint observations first."""
from summarize import *
from collections import defaultdict
import sys
def interval(z):
    a=np.asarray(z,dtype=float)
    assert len(a)==8
    width=2.364624*a.std(ddof=1)/np.sqrt(8)
    return tuple(float(v) for v in (a.mean(),a.mean()-width,a.mean()+width))

def metric(z,key):
    return np.array([float(r[key]) for r in z])
def mean(z,key):
    return metric(z,key).mean()
def contrast(v,label,check):
    center,lo,hi=interval(v)
    check.append(dict(metric=label,avg=center,lo=lo,hi=hi))
def bygroup(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out

def teachers():
    d=read('holdout')
    summary=[]
    for block in ('src','mem','dec.1.mem.q','dec.1.mem.k','dec.1.mem.v','dec.1.mem.o'):
        for obj in ['ce','fixed']:
            rows=[r for r in d if r['block']==block and r['objective'].startswith(obj)]
            for k in (['locality'] if block in ['src','mem'] else [])+['same_same','same_diff','diff_same','diff_diff_abs','diff_diff_neg']:
                values={}
                for step in ['0','1000','3000','6000']:
                    z=bygroup([r for r in rows if r['step']==step],['seed'])
                    values[step]=np.array([mean(z[s],k) for s in sorted(z)])
                delta=interval(values['6000']-values['0'])
                summary.append(dict(block=block,obj=obj,metric=k,**{x:v.mean() for x,v in values.items()},
                                    change=delta[0],lo=delta[1],hi=delta[2]))
    dump('verification',summary)
    real=read('real')
    results=[]
    for block in ('src','dec.1.mem.q','dec.1.mem.k','dec.1.mem.v','dec.1.mem.o'):
        for obj in ['ce','fixed']:
            for step in ('0','6000'):
                z=[r for r in real if r['step']==step and r['objective'].startswith(obj) and r['block']==block]
                results.append(dict(block=block,obj=obj,step=step,**{k:mean(z,k) for k in z[0] if '__' in k and not k.endswith(('_abs','_neg'))}))
    dump('voice',results)

def getmetrics(z):
    z=sorted(z,key=lambda r:int(r['step']))
    assert list(metric(z,'step'))==list(range(0,193,16))
    out={}
    for key,cutoff in [('gen',1.),('dev',.60)]:
        y=metric(z,key)
        out[key+'_area']=np.trapezoid(y,dx=1/12)
        out[key+'_last']=y[-1]
        out[key+'_tok']=float(z[-1][key+'_token'])
        out[key+'_exact']=float(z[-1][key+'_exact'])
        ix=np.flatnonzero(y<=cutoff)
        out[key+'_reach']=int(bool(len(ix)))
        out[key+'_examples']=int(ix[0]*256) if len(ix) else np.nan
    out['seconds']=float(z[-1]['seconds'])
    return out

def students():
    arms=['original','schedule','constant','forward','backward']
    groups=bygroup(read('students'),['seed','arm'])
    seeds=sorted({s for s,arm in groups})
    complete=[s for s in seeds if all(len(groups[s,a])==13 for a in arms)]
    if len(complete)!=8:
        print('Completed seeds',complete)
        return
    agg=[dict(seed=s,arm=a,**getmetrics(groups[s,a])) for s in complete for a in arms]
    dump('per_seed',agg)
    checks=[];totals=[]
    for a in arms:
        z=[r for r in agg if r['arm']==a]
        totals.append(dict(arm=a,**{k:mean(z,k) for k in z[0] if k not in ['seed','arm']}))
    dump('results',totals)
    for a,b in [('schedule','original'),('constant','original'),('schedule','constant'),('forward','original'),('backward','original'),('schedule','forward'),('schedule','backward')]:
        for key in list(totals[0])[1:]:
            delta=metric([r for r in agg if r['arm']==a],key)-metric([r for r in agg if r['arm']==b],key)
            contrast(delta,f'{a}-{b} {key}',checks)
    dump('differences',checks)
    grads=read('students_grad')
    diagnostics=[]
    for a in arms:
        for obj in ['ce','fixed']:
            for step in [0,32,96,192]:
                z=[r for r in grads if r['arm']==a and r['objective'].startswith(obj) and int(r['step'])==step]
                src=[r for r in z if r['block']=='src']
                q=[r for r in z if r['block']=='dec.1.mem.q']
                diagnostics.append(dict(arm=a,obj=obj,step=step,locality=mean(src,'locality'),same=mean(src,'same_diff'),unrelated=mean(src,'diff_diff_abs'),
                    q_shared=mean(q,'diff_same'),q_unrelated=mean(q,'diff_diff_abs')))
    dump('student_effects',diagnostics)
    for metric_name in ['locality','same_diff','diff_diff_abs','diff_same_abs']:
        for obj in ['ce','fixed']:
            by=bygroup([r for r in grads if r['objective'].startswith(obj) and r['block']=='src' and r['step']=='192'],['seed','arm'])
            contrast([mean(by[s,'schedule'],metric_name)-mean(by[s,'original'],metric_name) for s in complete],obj+' '+metric_name,checks)
    dump('differences',checks)
if __name__=='__main__':
    teachers()
    students()
