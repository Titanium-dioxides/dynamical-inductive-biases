from second import *
from velocity import Velocity
class Driver(Velocity):
    trace=torch.empty(0)
def launch(w):
    install();train.PathInertia=Driver
    if w=='plan':
        assert not Path('third_lock.json').exists()
        jobs=[[],[]]
        for i in range(12):
            s=80301+i
            a=[[s,o,t] for o in ['local','mixed'] for t in ['velocity','zero','shuffle']]
            random.Random(s+7).shuffle(a)
            jobs[i%2].extend(a)
        write('third_lock.json',dict(jobs=jobs,hashes={f:sha(f) for f in ['third.py','third.md','velocity.py','second.py','train.py','streams.py','clusters.json','inertia.py']}))
        return
    spec=read('third_lock.json')
    for p,h in spec['hashes'].items():assert sha(p)==h
    start=clock()
    for i,(s,o,t) in enumerate(spec['jobs'][int(w)]):
        p=Path(f'prior_{s}_{o}_{t}.npz')
        if not p.exists():
            a=trial(s,o,t)
            assert a['norm_error']<2e-5
            np.savez_compressed(p,**a,lock=sha('third_lock.json'))
            del a
            clean()
        print(i+1,p,round(clock()-start,1),flush=True)
    print('complete',w)
if __name__=='__main__':launch(sys.argv[1])
