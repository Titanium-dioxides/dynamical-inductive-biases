from stream import *
from control import Feedback
fixed={'base':1.,'prev':.7374,'half':.5,'low':.25,'zero':0.,'more':1.25}
variants=['down_high','up_high','down_rise','up_rise']
def run(seed,mode,external=None):
    torch.manual_seed(seed)
    (tr,same,panel,test),lens,perms=make(seed)
    m=Model().cuda()
    opt=optim(m)
    b=tr[0].clone()
    delta=torch.zeros((),device=device)
    if mode in fixed:delta.fill_(fixed[mode]-1)
    g,loss=setup(m,b,None if mode=='base' else delta)
    eg,ev=capture(lambda:score(m,panel))
    online=mode in variants
    if online:
        controller=Feedback(mode)
        pg,val=capture(lambda:probe(m,b[::2],False))
    if external is not None:
        assert len(external)==len(tr)//4
        ext=torch.tensor(external,device=device)
    else:assert online or mode in fixed
    coefs=torch.empty(len(tr)//4,device=device)
    cs=torch.zeros_like(coefs)
    rows=[];start=0;elapsed=0.
    for j,n in enumerate(lens):
        for t in range(n+1):
            if t in offsets(n):
                if t:elapsed+=clock()-then
                eg.replay();rows.append([j,t,ev.tolist()])
                then=clock()
            if t==n:break
            k=start+t
            if k%4==0:
                if online:
                    b.copy_(tr[k]);pg.replay()
                    cs[k//4].copy_(val)
                    delta.copy_(controller(val)-1.)
                if external is not None:delta.copy_(ext[k//4]-1)
                coefs[k//4].copy_(delta)
            update(m,b,tr[k],g,opt)
        start+=n
    # Only new test inputs after training. Rule identifiers and queries corrupted separately.
    final=score(m,test)
    wrong=test.clone();wrong[:,:,K]=wrong[:,:,K].roll(1,0)
    bad=score(m,wrong)
    wrong=test.clone();wrong[:,:,K+1]=V+R+(wrong[:,:,K+1]-V-R+1)%K
    q=score(m,wrong)
    return dict(seed=seed,tag=mode,rows=rows,lens=lens,perms=perms,terminal=final.tolist(),wrong=bad.tolist(),wrongq=q.tolist(),coupling=(coefs+1).tolist(),signal=cs.tolist(),seconds=elapsed,params=sum(a.numel() for a in m.parameters()),code={p:sha(p) for p in ['stream.py','run.py','control.py']})
def pilot(i):
    start=clock()
    for seed in range(51101+i,51105,2):
        order=list(fixed)+variants
        random.Random(seed).shuffle(order)
        for tag in order:
            p=f'dev_{seed}_{tag}.json'
            if not Path(p).exists():dump(p,run(seed,tag))
            print(p,round(clock()-start,2),flush=True)
            cleanup()
if __name__=='__main__':pilot(int(sys.argv[1]))
