from report import *
lock=load('confirm_lock.json')
records=[];means=[];pairs=[]
for path,h in lock['hashes'].items():assert sha(path)==h
for seed,tag in sum(lock['jobs'],[]):
    r=load(f'cf_{seed}_{tag}.json')
    assert r['lock']==sha('confirm_lock.json')
    assert r['seed']==seed and r['tag']==tag and r['params']==811904
    a=r['points']
    assert len(a)==38 and a[0][0]==0 and a[-1][0]==1024
    loss=sum((x[1]+y[1])*(y[0]-x[0])/2048 for x,y in zip(a,a[1:]))
    assert abs(loss-r['auc'])<1.e-8
    acc,wrong,conflict=r['controls']
    assert acc==r['terminal'][1]
    records.append(dict(seed=seed,tag=tag,auc=loss,terminal=r['terminal'][0],accuracy=acc,wrong=wrong,swapped=conflict,seconds=r['seconds'],wall=r['wall'],
                        first90=next((p[0] for p in a if p[2]>=.9),1024),hit90=int(max(p[2] for p in a)>=.9),
                        stable90=next((p[0] for p,q in zip(a[1:],a) if min(p[2],q[2])>=.9),1024)))
for seed in set(r['seed'] for r in records):
    rr=[load(f"cf_{seed}_{r['tag']}.json")['points'][0][1] for r in records if r['seed']==seed]
    assert len(rr)==7 and max(rr)-min(rr)<1.e-6
vals={}
for tag in ['base','fixed','permuted','backwards','uniform','constant','extracted']:
    rr=sorted([r for r in records if r['tag']==tag],key=lambda r:r['seed'])
    assert len(rr)==8
    z={k:np.array([r[k] for r in rr]) for k in list(rr[0].keys())[2:]}
    vals[tag]=z
    row=dict(tag=tag,**{k:v.mean() for k,v in z.items()})
    means.append(row)
    print(tag,*[round(row[k],6) for k in ['auc','accuracy','wrong','swapped','seconds','first90','stable90']])
for method,baselines in [('extracted',list(vals)[:-1]),('uniform',['base','constant'])]:
    for tag in baselines:
        for k in ['auc','accuracy','first90','stable90','seconds']:
            d=vals[method][k]-vals[tag][k]
            row=dict(method=method,control=tag,metric=k,**desc(d),relative=100*d.mean()/max(1.e-9,vals[tag][k].mean()),wins_lower=int((d<0).sum()))
            pairs.append(row)
            if k=='auc':print(method,tag,*[round(row[h],7) for h in ['mean','lo','hi','relative','wins_lower']])
write('confirm_seeds',records);write('confirm_means',means);write('confirm_pairs',pairs)
