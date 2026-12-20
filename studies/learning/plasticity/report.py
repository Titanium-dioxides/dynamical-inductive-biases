"""Only numpy and Python's standard library are needed to analyze saved runs."""
from pathlib import Path
import numpy as np
import csv
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def grouped(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    return d
def avg(z):
    return float(np.mean(z))
def values(rows,k):
    return np.array([float(r[k]) for r in rows])
def interval(d):
    assert len(d)==8
    half=2.364624*d.std(ddof=1)/np.sqrt(8)
    return float(d.mean()),float(d.mean()-half),float(d.mean()+half)
def metrics(rows):
    rows=sorted(rows,key=lambda r:int(r['step']))
    steps=values(rows,'step')
    assert list(steps)==list(range(0,193,16))
    data={}
    for key,threshold in [('gen',1.),('dev',.60)]:
        y=values(rows,key)
        data[key+'_auc']=float(np.trapezoid(y,dx=1/12))
        data[key+'_loss']=float(y[-1])
        data[key+'_tok']=float(rows[-1][key+'_tok'])
        data[key+'_exact']=float(rows[-1][key+'_exact'])
        passing=np.flatnonzero(y<=threshold)
        data[key+'_reached']=int(bool(len(passing)))
        if len(passing):
            j=passing[0]
            assert j>0
            t=(threshold-y[j-1])/(y[j]-y[j-1])
            data[key+'_count']=int(j*256)
            data[key+'_interp']=float((j-1+t)*256)
            data[key+'_time']=float(rows[j]['seconds'])
        else:
            for k in ('_count','_interp','_time'):data[key+k]=float('nan')
    data['seconds']=float(rows[-1]['seconds'])
    return data

def graph_summary(rows):
    actual=[r for r in rows if int(r['committed'])]
    def total(z,key):return values(z,key).sum()
    def ratio(z,a,b):return total(z,a)/total(z,b)
    assert len(actual)==23 and len(rows)==24
    for old,new in zip(rows,rows[1:]):
        assert int(old['pairs'])==int(new['prior'])
    for r in actual:
        assert int(r['pairs'])==int(r['prior'])+int(r['created'])-int(r['removed'])
    return dict(fraction=2*ratio(actual,'pairs','rows'),
           selected_cos=ratio(actual,'cos_sum','pairs'),
           subsequent_cos=ratio(rows,'next_cos_sum','prior'),
           subsequent_conflict=ratio(rows,'conflict','prior'),
           removed_fraction=ratio(actual,'removed','prior'),
           created=int(total(actual,'created')),removed=int(total(actual,'removed')),
           conflict=int(total(actual,'conflict')),cut=int(total(actual,'cut_conflict')),
           align_delta=avg(values(rows[1:],'alignment_delta')),max_norm_error=values(rows,'norm_err').max())

def summarize(prefix,arms,seeds):
    data=read(prefix+'curves')
    groups=grouped(data,['seed','arm'])
    if len(groups)!=8*len(arms):
        print(prefix,'not yet complete',len(groups))
        return
    assert all([len(groups[str(s),a])==13 for s in seeds for a in arms])
    for s in seeds:
        for a in arms:
            for key in ['gen','dev','gen_tok','dev_tok']:
                assert groups[str(s),a][0][key]==groups[str(s),'independent'][0][key]
        if not prefix:
            for k in ['gen','dev']:
                assert groups[str(s),'dynamic'][1][k]==groups[str(s),'frozen'][1][k]
    per=[dict(seed=s,arm=a,**metrics(groups[str(s),a])) for a in arms for s in seeds]
    save(prefix+'per_seed',per)
    means=[];diffs=[]
    for a in arms:
        scores={k:values([r for r in per if r['arm']==a],k) for k in list(per[0])[2:]}
        means.append(dict(arm=a,**{k:avg(v) for k,v in scores.items()}))
        if a=='independent':continue
        for b in (['independent']+[arm for arm in arms[2:]] if a==arms[1] else ['independent']):
            for k,z in scores.items():
                peer=values([r for r in per if r['arm']==b],k)
                d=z-peer
                val,lo,hi=interval(d)
                diffs.append(dict(arm=a,control=b,metric=k,delta=val,low=lo,high=hi,
                                  lower=int((d<0).sum()),higher=int((d>0).sum())))
    save(prefix+'results',means)
    save(prefix+'paired',diffs)
    graphs=read(prefix+'graphs')
    gg=grouped(graphs,['seed','arm','block'])
    gm=[dict(seed=int(s),arm=a,block=b,**graph_summary(z)) for (s,a,b),z in gg.items()]
    save(prefix+'network_per_seed',gm)
    summary=[]
    for a in arms[1:]:
        for b in ('attn','ff'):
            z=[r for r in gm if r['arm']==a and r['block']==b]
            assert len(z)==8
            summary.append(dict(arm=a,block=b,**{k:avg(values(z,k)) for k in list(z[0])[3:]}))
    save(prefix+'network',summary)
    checks=read(prefix+'checks')
    assert len(checks)==8*(len(arms)-1)*24 and max(values(checks,'error'))==0
    assert all(r['cut']==r['conflict'] for r in gm if r['arm']==arms[1])
    print(prefix,'commits',int(values(checks,'committed').sum()),'checks',len(checks),'max_norm_error',max(values(graphs,'norm_err')))
    for row in means:
        print(row['arm'],*[round(row[k],5) for k in ['gen_auc','gen_loss','gen_count','gen_interp','dev_count','seconds']])
    for d in diffs:
        if d['arm']==arms[1] and d['metric'] in ('gen_auc','gen_count','gen_interp','seconds'):
            print(d['control'],d['metric'],*[round(d[k],6) for k in ('delta','low','high','lower','higher')])
if __name__=='__main__':
    summarize('',('independent','dynamic','frozen','shuffle'),range(3081,3089))
    summarize('extra_',('independent','contrast','permuted'),range(4171,4179))
