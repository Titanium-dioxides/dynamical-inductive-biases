from stream import *
def observe(seed):
    torch.manual_seed(seed)
    (tr,same,panel,test),lens,perms=make(seed)
    m=Model().cuda()
    b=tr[0].clone();g,loss=setup(m,b,None)
    opt=optim(m)
    # Independent probe examples held constant within a fork pair.
    px=torch.cat([a[:32] for a in [panel[0],panel[1],panel[2]]])
    def diagnostic():
        c,mis=probe(m,px)
        return c.view(3,32,8,8).mean(1),mis.view(3,32,8,8).mean(1)
    pg,(c,mis)=capture(diagnostic)
    eg,ev=capture(lambda:score(m,panel))
    rows=[];start=0
    for j,n in enumerate(lens):
        px.copy_(torch.cat([panel[k,:32] for k in (j,max(j-1,0),(j+1)%R)]))
        for label,stream in ([('stay',same),('new',tr)] if j else [('new',tr)]):
            if label=='stay':
                cache=deepcopy(m.state_dict()),deepcopy(opt.state_dict())
            for t in range(n+1):
                if t in offsets(n):
                    pg.replay();eg.replay()
                    rows.append(dict(rule=j,branch=label,t=t,metrics=ev.tolist(),c=c.tolist(),mis=mis.tolist()))
                if t<n:update(m,b,stream[start+t],g,opt)
            if label=='stay':
                m.load_state_dict(cache[0]);opt.load_state_dict(cache[1])
                del cache
        start+=n
    return dict(seed=seed,rows=rows,lens=lens,perms=perms,terminal=score(m,test).tolist(),code=sha('stream.py'),observe=sha('observe.py'))
if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):
        t=clock();o=observe(seed)
        dump(f'obs_{seed}.json',o)
        for r in o['rows']:
            if r['branch']=='new' and r['t']==o['lens'][r['rule']]:
                print(seed,r['rule'],[round(a[1],3) for a in r['metrics']],flush=True)
        print(seed,'elapsed',round(clock()-t,1),flush=True)
        cleanup()
