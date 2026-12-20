from report import *
cfg=load('route_lock.json')
for p,h in cfg['hashes'].items():assert sha(p)==h
rows=[];means=[];pairs=[]
for task,seed,tag,n in sum(cfg['jobs'],[]):
    z=load(f'route_{task}_{seed}_{tag}.json')
    assert z['lock']==sha('route_lock.json')
    a=z['points']
    assert a[-1][0]==n and len(a)==(17 if task=='lm' else 38)
    auc=sum((x[1]+y[1])*.5*(y[0]-x[0]) for x,y in zip(a,a[1:]))/n
    assert abs(z['auc']-auc)<1.e-6
    row=dict(task=task,seed=seed,tag=tag,auc=auc,final=a[-1][1],terminal=z['terminal'][0],accuracy=z['terminal'][1],seconds=z['seconds'],wall=z['wall'],params=z['params'])
    if task=='recall':
        row.update(wrong_key=z['controls'][1],wrong_value=z['controls'][2],first90=next((x[0] for x in a if x[2]>=.9),n),hit90=int(max(x[2] for x in a)>=.9))
        assert z['controls'][0]==row['accuracy']
    else:row.update(wrong_key=0,wrong_value=0,first90=0,hit90=0)
    rows.append(row)
write('route_seeds',rows)
for task in ['lm','recall']:
    table={}
    for tag in ['base','static','shuffle','reverse','dynamic','attenuate']:
        rr=sorted([r for r in rows if r['task']==task and r['tag']==tag],key=lambda r:r['seed'])
        assert len(rr)==8
        vals={k:np.array([r[k] for r in rr]) for k in list(rows[0].keys())[3:]}
        table[tag]=vals
        row=dict(task=task,tag=tag,**{k:v.mean() for k,v in vals.items()})
        means.append(row)
        print(task,tag,*[round(row[k],6) for k in ['auc','terminal','accuracy','seconds','wrong_key','wrong_value','first90']])
    for focus in ['dynamic','attenuate']:
        for tag,control in table.items():
            if tag==focus:continue
            for k in ['auc','terminal','accuracy','seconds','first90']:
                x=table[focus][k]-control[k]
                row=dict(task=task,method=focus,control=tag,metric=k,**desc(x),relative=100*x.mean()/max(1.e-9,control[k].mean()))
                pairs.append(row)
                if k=='auc':print(focus,tag,*[round(row[k],6) for k in ['mean','lo','hi','relative']],row['positive'])
write('route_means',means);write('route_paired',pairs)
