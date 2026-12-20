"""Measure first crossing on every step with the same data, plus frozen difference control."""
from functools import partial
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report import read,interval,metrics
import train as tr
import numpy as np
arms={'independent':'independent','contrast':'dynamic','fixed':'frozen'}
def replay(label):
    tr.torch.set_num_threads(3)
    tr.share=partial(tr.share,rho=-.60)
    rng=np.random.default_rng(412073)
    dev=tr.pack('dev',rng,192)
    gen=tr.pack('gen',rng,192)
    known=read('extra_curves')
    allrows=[];summary=[];checks_all=[];curves=[]
    for seed in range(4171,4179):
        data=tr.pack('train',np.random.default_rng(seed+780),tr.STEPS*16)
        batches=list(zip(*(t.split(16) for t in data)))
        seq=[]
        def monitor(step,net):
            if not seq or seq[-1]['gen']>1.:
                seq.append(dict(seed=seed,arm=label,step=step,gen=tr.evaluate(net,gen)[0]))
        curve,checks,_=tr.run(seed,arms[label],batches,dev,gen,monitor)
        if label!='fixed':
            old=[r for r in known if int(r['seed'])==seed and r['arm']==label]
            assert len(old)==len(curve)==13
            assert all(float(r[k])==z[k] for r,z in zip(old,curve) for k in ['dev','gen'])
        for r in curve+checks:r['arm']=label
        assert seq[-1]['gen']<=1 and all(seq[r['step']]['gen']==r['gen'] for r in curve if r['step']<len(seq))
        allrows+=seq
        summary.append(dict(seed=seed,arm=label,samples=16*seq[-1]['step'],gen_auc=metrics(curve)['gen_auc']))
        print(summary[-1],flush=True)
        if label=='fixed':
            checks_all+=checks
            curves+=curve
    tr.save('dense_'+label,allrows)
    if label=='fixed':
        tr.save('fixed_checks',checks_all)
        tr.save('fixed_curves',curves)
    return summary
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        runs=dict(zip(arms,pool.map(replay,arms)))
    tr.save('dense_summary',sum(runs.values(),[]))
    for metric in ['samples','gen_auc']:
        scores={a:np.array([r[metric] for r in records]) for a,records in runs.items()}
        for a,z in scores.items():
            print(a,metric,z.mean(),z)
            if a!='contrast':print('contrast minus',a,interval(scores['contrast']-z))


