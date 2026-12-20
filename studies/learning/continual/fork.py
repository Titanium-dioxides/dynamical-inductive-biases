from run import *
def fork(s):
    torch.manual_seed(s)
    (tr,_,panel,test),lens,perms=make(s)
    m=Model().cuda();opt=optim(m)
    b=tr[0].clone()
    delta=torch.tensor(fixed['prev']-1,device=device)
    g,loss=setup(m,b,delta)
    pg,v=capture(lambda:probe(m,b[::2],False))
    eg,ev=capture(lambda:score(m,panel))
    hist=Feedback('down_rise')
    start=0;logs=[]
    for j,n in enumerate(lens):
        if j:
            weights=deepcopy(m.state_dict())
            state=deepcopy(opt.state_dict())
            past=hist.slow.clone()
        for tag in (['up_high','down_rise','half','base','prev','ref'] if j else ['ref']):
            if j:
                m.load_state_dict(weights);opt.load_state_dict(deepcopy(state))
                hist.slow=past.clone()
            alpha=fixed.get(tag,fixed['prev'])
            delta.fill_(alpha-1.)
            steps=n if tag=='ref' else 32
            trace=[];signals=[]
            for t in range(steps+1):
                if j and t in [0,4,8,16,32]:
                    eg.replay()
                    trace.append(ev.tolist())
                if t==steps:break
                if t%4==0 and tag in ('ref','up_high','down_rise'):
                    b.copy_(tr[start+t]);pg.replay()
                    if tag=='up_high':delta.copy_(.25+.75*((v-.16)/.2).clamp(0,1)-1)
                    elif tag=='down_rise':delta.copy_(hist(v)-1)
                    else:hist(v)
                    if t<32:signals.append(torch.stack([v,delta+1]))
                update(m,b,tr[start+t],g,opt)
            if j:logs.append(dict(j=j,tag=tag,trace=trace,signals=torch.stack(signals).tolist() if signals else []))
        start+=n
    return dict(seed=s,lens=lens,logs=logs,code={f:sha(f) for f in ['fork.py','fork.md','run.py','control.py','stream.py']})
if __name__=='__main__':
    ts=clock()
    for seed in range(53001+int(sys.argv[1]),53017,2):
        name=f'fork_{seed}.json'
        if not Path(name).exists():dump(name,fork(seed))
        cleanup();print(seed,clock()-ts,flush=True)
