"""Post-hoc matched tests of amplitude and timing on the confirmation seeds."""
import confirm as c
from train import *
import random
def schedule(task,tag,n):
    assert task=='recall' and n==1024
    full=c.strengths(task,'uniform' if tag=='peak_scalar' else 'extracted',n)
    if tag in ('peak_scalar','peak_matrix'):
        return {0:full[48]}
    assert tag=='two_means'
    bounds=sorted(set(full)|{128,n})
    def avg(a,b):
        return sum((v-u)*full[max(k for k in full if k<=u)] for u,v in zip(bounds,bounds[1:]) if a<=u<b)/(b-a)
    return {0:avg(0,128),128:avg(128,n)}
def plan():
    validate()
    assert not Path('timing_lock.json').exists()
    jobs=[[],[]]
    for i in range(8):
        seed=40101+i
        tags=['peak_matrix','peak_scalar','two_means']
        random.Random(seed+3600).shuffle(tags)
        jobs[i%2].extend([[seed,tag] for tag in tags])
    dump('timing_lock.json',dict(jobs=jobs,hashes={p:digest(p) for p in ['timing.py','confirm.py','route.py','confirm_lock.json','lock.json']}))
def run(worker):
    validate()
    spec=read('timing_lock.json')
    for f,h in spec['hashes'].items():assert digest(f)==h
    lock=open('timing'+str(worker)+'.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c.r.routing=schedule
    c.r.data=lambda task,seed,n:data(task,40191 if seed==39490 else seed,n)
    mon=data('recall',40190,32)
    for j,(seed,tag) in enumerate(spec['jobs'][worker]):
        p=Path(f'tm_{seed}_{tag}.json')
        if not p.exists():
            out=c.r.job('recall',seed,tag,1024,mon)
            out['lock']=digest('timing_lock.json')
            dump(p,out)
            cleanup()
        print(j+1,p,flush=True)
    print('complete',worker)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:run(int(sys.argv[1]))
