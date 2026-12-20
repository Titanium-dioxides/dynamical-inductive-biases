"""New seeds, matched attenuating controls. Reuses the frozen student's exact training loop."""
import route as r
from train import *
import random
tags=['base','extracted','permuted','backwards','fixed','uniform','constant']
native=r.routing
def strengths(task,tag,n):
    src=dict(base='base',extracted='dynamic',permuted='shuffle',backwards='reverse',fixed='static',uniform='dynamic',constant='static')
    sched=native(task,src[tag],n)
    full=native(task,'dynamic',n)
    # Equal mean signed intervention over the 24 eligible pairs.
    i=torch.arange(8,device=dev)//2
    mask=i[:,None]>i[None,:]
    for t,x in sched.items():
        if tag in ('constant','uniform'):sched[t]=torch.full_like(x,float(x[mask].mean()))
        if tag=='permuted':sched[t]=x*(full[t][mask].mean()/x[mask].mean())
    return {t:-x for t,x in sched.items()}
def plan():
    validate()
    assert not Path('confirm_lock.json').exists()
    jobs=[[],[]]
    for i in range(8):
        seed=40101+i
        order=tags.copy()
        random.Random(seed+2900).shuffle(order)
        for tag in order:jobs[i%2].append([seed,tag])
    s=strengths('recall','permuted',1024)
    i=torch.arange(8,device=dev)//2
    print('coefficient bounds',[(float(w[i[:,None]>i[None,:]].min()),float(w[i[:,None]>i[None,:]].max())) for w in s.values()])
    dump('confirm_lock.json',dict(jobs=jobs,hashes={p:digest(p) for p in ['route.py','confirm.py','confirm.md','lock.json']}))
def main(w):
    cfg=read('confirm_lock.json')
    validate()
    for p,h in cfg['hashes'].items():assert digest(p)==h
    lock=open('confirm'+str(w)+'.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r.routing=strengths
    r.data=lambda task,seed,n:data(task,40191 if seed==39490 else seed,n)
    mon=data('recall',40190,32)
    start=time.time()
    for j,(seed,tag) in enumerate(cfg['jobs'][w]):
        p=Path(f'cf_{seed}_{tag}.json')
        if p.exists():
            assert read(p)['lock']==digest('confirm_lock.json')
            continue
        out=r.job('recall',seed,tag,1024,mon)
        out['lock']=digest('confirm_lock.json')
        dump(p,out)
        print(j+1,p,round(time.time()-start,1),flush=True)
        cleanup()
    print('complete',w)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:main(int(sys.argv[1]))
