"""Report all pre-specified comparisons and exploratory ablation. NumPy only."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ('base', 'fixed', 'learned','shuffled','matrix')
SEEDS = range(7901,7909)


def read(stem):
    with (ROOT/(stem+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def write(stem,rows):
    with (ROOT/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def series(rows,k):
    return np.array([float(r[k]) for r in rows])


def paired(diff):
    mu=diff.mean()
    h=2.364624*diff.std(ddof=1)/np.sqrt(8)
    return dict(delta=mu,low=mu-h,high=mu+h,lower=int((diff<0).sum()),
                tied=int((diff==0).sum()),higher=int((diff>0).sum()))


def subset(data,seed,mode):
    return [r for r in data if int(r['seed'])==seed and r['mode']==mode]


def summarize():
    data=read('curves')+read('ablation')
    probes=read('probes')
    relations=read('relations')
    assert len(data)==40*13 and len(relations)==16*46*2
    grid=sorted(set(range(0,193,16)) | set(range(81,145)))
    assert len(probes)==32*len(grid)
    records=[];table=[];scores={}
    for mode in MODES:
        rows=[]
        for seed in SEEDS:
            seq=subset(data,seed,mode)
            assert list(series(seq,'step'))==list(range(0,193,16))
            base=subset(data,seed,'base')
            assert all(seq[0][k]==base[0][k] for k in ('gen','dev','gen_tok','dev_tok'))
            z=dict(seed=seed,mode=mode)
            for k in ('gen','dev'):
                z[k+'_auc']=np.trapezoid(series(seq,k),dx=1/12)
            for k in ('gen','dev','gen_tok','dev_tok','gen_exact','dev_exact'):
                z[k]=float(seq[-1][k])
            if mode!='matrix':
                obs=subset(probes,seed,mode)
                assert list(series(obs,'step'))==grid
                assert [r['gen'] for r in obs if int(r['step'])%16==0]==[r['gen'] for r in seq]
                crossing=next(r for r in obs if float(r['gen'])<=1.)
                s=int(crossing['step'])
                if not 81<s<144:
                    print('Boundary/outside dense interval:',seed,mode,s)
                z.update(steps=s,samples=16*s,hit_seconds=float(crossing['seconds']),
                         seconds=float(seq[-1]['seconds']))
            rows.append(z)
        records+=rows
        scores[mode]={k:series(rows,k) for k in list(rows[0])[2:]}
        table.append(dict(mode=mode,**{k:a.mean() for k,a in scores[mode].items()}))
    write('per_seed',records)
    write('means',table)
    pairs=[]
    for control in ['fixed','base','shuffled','matrix']:
        for k,v in scores[control].items():
            pairs.append(dict(control=control,metric=k,**paired(scores['learned'][k]-v)))
    write('paired',pairs)
    phases=[]
    for mode in ['learned','shuffled']:
        for block in ['attn','ff']:
            for low,high in [(9,64),(65,128),(129,192)]:
                obs=[r for r in relations if r['mode']==mode and r['block']==block
                     and low<=int(r['step'])<=high]
                assert len(obs)==8*(14 if low==9 else 16)
                phases.append(dict(mode=mode,block=block,end=high,
                    **{k:series(obs,k).mean() for k in ['positive','negative','change',
                        'pos_strong','neg_strong','channels_std']}))
    write('phases',phases)
    print('Max norm error',series(relations,'norm_err').max())
    print('Range of first observations:', min(r['steps'] for r in records if 'steps' in r),
          max(r['steps'] for r in records if 'steps' in r))
    for z in table:
        print(z['mode'],*[round(x,6) for x in list(z.values())[1:]])
    for z in pairs:
        if z['metric'] in ('gen_auc','gen','samples','seconds','hit_seconds'):
            print(*z.values())
    for z in phases[:6]:
        print(z['block'],z['end'],*[round(x,4) for x in list(z.values())[3:]])


if __name__=='__main__':
    summarize()
