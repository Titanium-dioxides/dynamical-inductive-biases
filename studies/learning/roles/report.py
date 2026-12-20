"""Run in this folder. Only requires NumPy and local metrics."""
import numpy as np,hashlib,json,csv
from pathlib import Path
steps=[0,16,64,128,256,512,1024,1536,2048]
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(f,rows):
    with open(f+'.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def desc(x):
    x=np.asarray(x);h=x.std(ddof=1)*2.364624251/np.sqrt(len(x))
    return dict(mean=x.mean(),lo=x.mean()-h,hi=x.mean()+h,positive=int((x>0).sum()))
def summarize(a):
    n=a.shape[-1]
    i,j=np.triu_indices(n,1)
    near=(j//2-i//2)==1
    far=(j//2-i//2)>=n//4
    z=a[...,i,j]
    aa=(i%2==0)&(j%2==0)
    ff=(i%2==1)&(j%2==1)
    return dict(all=z.mean(-1),AA=z[...,aa].mean(-1),FF=z[...,ff].mean(-1),
                mixed=z[...,~(aa|ff)].mean(-1),adjacent_FF=z[...,near&ff].mean(-1),
                distant_FF=z[...,far&ff].mean(-1),adjacent_AA=z[...,near&aa].mean(-1))
def graphs():
    data=[np.load(f'measure_{s}.npz') for s in range(10201,10209)]
    assert all(str(a['code'])==sha('measure.py') for a in data)
    arr=lambda k:np.stack([d[k] for d in data]).astype(float)
    err=arr('invariance')
    print('max logit/grad/graph/TV',err.max((0,1)),'mean TV',err[:,:,3].mean())
    graphs=arr('monitor').mean(2)
    ref=arr('graph')[:4].mean((0,2))
    idx=np.triu_indices(12,1)
    rows=[];scores=[]
    for tag,x in [('discover',ref),('confirm',graphs[4:].mean(0)),('monitor',graphs.mean(0))]:
        table=summarize(x)
        for i,t in enumerate(steps):
            corr=np.corrcoef(x[i][idx],ref[i][idx])[0,1]
            row=dict(split=tag,t=t,pattern_corr=corr,**{k:v[i] for k,v in table.items()})
            rows.append(row)
            if tag=='confirm':print('confirm',t,*(round(float(q),4) for q in list(row.values())[2:]))
    by=summarize(graphs)
    for j,t in enumerate(steps):
        for i in range(8):scores.append(dict(seed=10201+i,t=t,**{k:v[i,j] for k,v in by.items()}))
    write('graph_stats',rows);write('by_seed',scores)
    np.savez_compressed('graphs.npz',source=ref,confirm=graphs[4:].mean(0),raw=graphs)
    if Path('teacher_18573.npz').exists():
        out=[]
        for s in (0,18572,18573):
            z=np.load(f'teacher_{s}.npz')
            assert str(z['code'])==sha('teacher_graph.py')
            for k,name in enumerate(['same','mismatch']):
                row=dict(seed=s,kind=name,**summarize(z['graph'][:,k].mean(0)))
                print('teacher',s,name,*(round(float(q),5) for q in list(row.values())[2:]))
                out.append(row)
        write('teacher',out)
def students():
    cfg=load('lock.json')
    for f,h in cfg.items():
        if Path(f).exists():assert sha(f)==h,f
    jobs=sum(load('jobs.json'),[])
    assert len(jobs)==112
    rows=[]
    for j in jobs:
        f='result_%s_%d_%s.json'%(j['task'],j['seed'],j['tag'])
        r=load(f)
        assert r['job']==j and r['lock']==sha('lock.json')
        assert len(r['points'])==17
        area=sum((a[1]+b[1])/2 for a,b in zip(r['points'],r['points'][1:]))/16
        assert abs(area-r['auc'])<1.e-7
        rows.append(dict(task=j['task'],seed=j['seed'],tag=j['tag'],auc=area,monitor=r['final'],terminal=r['terminal'][0],
            accuracy=r['terminal'][1],seconds=r['seconds'],elapsed=r['elapsed'],params=r['params'],fold=r['fold_err']))
    write('student_seeds',rows)
    means=[];paired=[]
    for task in ['lm','recall']:
        matrix={}
        for tag in ['base','private','static','shuffle','reverse','dynamic','inverse']:
            rr=sorted([r for r in rows if r['task']==task and r['tag']==tag],key=lambda r:r['seed'])
            assert len(rr)==8
            vals={m:np.array([r[m] for r in rr]) for m in list(rr[0].keys())[3:]}
            matrix[tag]=vals
            row=dict(task=task,tag=tag,**{k:z.mean() for k,z in vals.items()})
            print(task,tag,*[round(row[k],6) for k in ['auc','monitor','terminal','accuracy','seconds']])
            means.append(row)
        for tag,v in matrix.items():
            for focal in ['dynamic','inverse']:
                if tag==focal:continue
                for m in ['auc','terminal','accuracy','monitor','seconds']:
                    diff=matrix[focal][m]-v[m]
                    row=dict(task=task,method=focal,control=tag,metric=m,**desc(diff),relative=100*diff.mean()/max(1.e-10,v[m].mean()))
                    paired.append(row)
                    if m=='auc' and focal=='dynamic':print(tag,*[round(row[k],6) for k in ['mean','lo','hi','relative']],row['positive'])
    write('student_means',means);write('paired',paired)
    print('max fold',max(r['fold'] for r in rows))
if __name__=='__main__':graphs();students()
