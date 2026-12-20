"""Paired t intervals for the seven recipients only, frozen minus control."""
from analyze import read,write,subset,series
import numpy as np


def summarize_transfer():
    rows = read('curves')+read('transfer')
    records=[]
    for seed in range(7902,7909):
        for mode in ['frozen','learned','fixed','base']:
            z=subset(rows,seed,mode)
            assert list(series(z,'step'))==list(range(0,193,16))
            assert z[0]['gen']==subset(rows,seed,'base')[0]['gen']
            records.append(dict(mode=mode,seed=seed,gen_auc=np.trapezoid(series(z,'gen'),dx=1/12),
                                gen=float(z[-1]['gen']),seconds=float(z[-1]['seconds'])))
    write('transfer_per_seed',records)
    stats=[]
    for mode in ['learned','fixed','base']:
        for k in ['gen_auc','gen','seconds']:
            def score(name):
                return series([r for r in records if r['mode']==name],k)
            f=score('frozen')
            c=score(mode)
            delta=f-c
            half=2.446912*delta.std(ddof=1)/np.sqrt(7)
            stats.append(dict(control=mode,metric=k,frozen=f.mean(),control_mean=c.mean(),
                              delta=delta.mean(),lo=delta.mean()-half,hi=delta.mean()+half,
                              frozen_lower=int((delta<0).sum())))
            print(*stats[-1].values())
    write('transfer_paired',stats)


if __name__=='__main__':
    summarize_transfer()
