"""Summarize paired trajectories and estimated loss at a common training time."""
from pathlib import Path
import csv
import numpy as np
ROOT=Path(__file__).resolve().parent
LEVELS={'digits':.65, 'sort':.85, 'recall':.6}


def read(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def arr(rows,k):
    return np.array([float(r[k]) for r in rows])


def stats(v):
    h=2.364624*v.std(ddof=1)/np.sqrt(8)
    return dict(delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h,
                lower=int((v<0).sum()),higher=int((v>0).sum()))


def summarize(source='curves',modes=('base','transfer','tile'),seeds=range(9101,9109),
              configs=None,stem=''):
    data=read(source)
    grouped={}
    for z in data:
        key=(z['task'],int(z['width']),int(z['seed']),z['mode'])
        grouped.setdefault(key,[]).append(z)
    if configs is None:
        configs=[(task,d) for task in LEVELS for d in [48,96]]
    assert len(grouped)==len(configs)*len(seeds)*len(modes)
    details=[]; results=[]; comparisons=[]
    for task,d in configs:
        rows=[]
        for seed in seeds:
            runs={k:grouped[task,d,seed,k] for k in modes}
            common=min(float(seq[-1]['seconds']) for seq in runs.values())
            for mode,seq in runs.items():
                steps=arr(seq,'step')
                assert list(steps)==list(range(0,161,4))
                ref='narrow' if mode in ('narrow','lean') else modes[0]
                assert np.allclose(arr(seq,'loss')[:3],arr(runs[ref],'loss')[:3],rtol=2.e-5,atol=1.e-6)
                losses=arr(seq,'loss')
                times=arr(seq,'seconds')
                assert np.all(np.diff(times)>0) and np.isfinite(losses).all()
                good=np.flatnonzero(losses<=LEVELS[task])
                j=int(good[0]) if len(good) else -1
                # Integrate at exactly matched (shorter) training time by linear interpolation.
                checkpoints=times[times<common]
                axis=np.r_[checkpoints,common]
                z=dict(task=task,width=d,seed=seed,mode=mode,params=int(seq[-1]['params']),
                       persistent_bytes=int(seq[-1]['bytes']),auc=np.trapezoid(losses,steps)/160,
                       final=losses[-1],acc=float(seq[-1]['acc']),exact=float(seq[-1]['exact']),
                       reached=int(len(good)>0),samples=steps[j]*32,hit_seconds=times[j],
                       seconds=times[-1],common=common,wall_auc=np.trapezoid(np.interp(axis,times,losses),axis)/common,
                       wall_final=np.interp(common,times,losses))
                rows.append(z)
        details+=rows
        metrics=list(rows[0])[4:]
        scores={a:{k:arr([r for r in rows if r['mode']==a],k) for k in metrics} for a in modes}
        for mode,vals in scores.items():
            avg={k:v.mean() for k,v in vals.items()}
            results.append(dict(task=task,width=d,mode=mode,**avg))
            print(task,d,mode,*[round(avg[k],5) for k in ('auc','final','acc','exact','reached','samples','hit_seconds','seconds','wall_auc')])
        for a,b in [(a,b) for i,a in enumerate(modes) for b in modes[:i]]:
            for k in metrics:
                x,y=scores[a][k],scores[b][k]
                comparisons.append(dict(task=task,width=d,mode=a,control=b,metric=k,
                    relative=(x.mean()/y.mean()-1)*100 if y.mean() else '',**stats(x-y)))
    save(stem+'per_seed',details)
    save(stem+'means',results)
    save(stem+'paired',comparisons)
    for r in comparisons:
        if r['metric']=='auc':
            print(r['task'],r['width'],r['mode'],r['control'],
                  *[round(r[k],5) for k in ('relative','delta','lo','hi','lower')])


if __name__=='__main__':
    summarize()
