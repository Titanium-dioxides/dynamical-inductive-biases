"""Replication with the second pass independently reordered and no trace carry from validation."""
from third import *
from streams import streams as original
from inertia import PathInertia as Multi

def reordered(seed,order):
    x,m,t,y=original(seed,'local')
    rng=np.random.default_rng(seed*37+7)
    idx=rng.permutation(8)
    while idx[0]==7:idx=rng.permutation(8)
    x[W+256:]=x[W+256:].reshape(8,32,B,T+1)[idx].reshape(256,B,T+1)
    y[256:]=y[256:].reshape(8,32)[idx].reshape(256)
    return x,m,t,y
def select(tag):
    train.streams=reordered
    if tag in ['zero','multi']:
        train.PathInertia=Multi
        train.stepper=step_base
    elif tag=='agree':install()
    elif tag=='velocity':install();train.PathInertia=Driver
    else:raise ValueError(tag)
def run_repeat(w):
    if w=='plan':
        assert not Path('revisit_lock.json').exists()
        jobs=[[],[]]
        for i in range(16):
            s=i+80401
            tags=['multi','zero','agree','velocity']
            random.Random(s*9).shuffle(tags)
            jobs[i%2].extend([[s,t] for t in tags])
        write('revisit_lock.json',dict(jobs=jobs,hashes={p:sha(p) for p in ['repeat.py','moment.py','velocity.py','inertia.py','streams.py','train.py','third.py','second.py','revisit.md','clusters.json']}))
        return
    spec=read('revisit_lock.json')
    for f,h in spec['hashes'].items():assert sha(f)==h
    begin=clock()
    for i,(s,t) in enumerate(spec['jobs'][int(w)]):
        p=Path(f'revisit_{s}_{t}.npz')
        select(t)
        if not p.exists():
            a=trial(s,'revisit',t)
            np.savez_compressed(p,**a,lock=sha('revisit_lock.json'))
            del a
            clean()
        print(i+1,p,round(clock()-begin,1),flush=True)
    print('complete',w)
if __name__=='__main__':run_repeat(sys.argv[1])
