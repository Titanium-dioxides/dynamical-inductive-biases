from train import *
@torch.no_grad()
def saved(m,opt):
    vals=list(m.parameters())+[v for state in opt.state.values() for v in state.values()]
    return [(v,v.clone()) for v in vals]
@torch.no_grad()
def restore(old):
    for p,x in old:p.copy_(x)
def counter(seed):
    torch.manual_seed(seed)
    dataset,mon,_,y=streams(seed,'local')
    x,mon=[torch.tensor(a,device=dev,dtype=torch.long) for a in [dataset,mon]]
    m=Net().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0015,betas=(.9,.95),weight_decay=.01,capturable=True,fused=True)
    rule=PathInertia([(q.up.weight,q.down.weight) for q in m.blocks])
    b=x[0].clone();active=torch.zeros((),device=dev)
    start=saved(m,opt)
    g,(loss,aux,_)=capture(lambda:stepper(m,b,opt,rule,active))
    eg,(ev,_)=capture(lambda:evaluate(m,mon))
    @torch.no_grad()
    def observe():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            _,a=m(b[:,:-1])
        return rule.before(a)[0]
    og,_=capture(observe)
    restore(start);rule.trace.zero_()
    for state in opt.state.values():
        for v in state.values():v.zero_()
    for t in range(W):
        b.copy_(x[t]);g.replay()
    checkpoint=saved(m,opt);warm=rule.trace.clone()
    eg.replay();initial=ev.clone()
    hist=[]
    for j in range(8):
        rule.trace.copy_(warm)
        for t in range(16):
            b.copy_(x[W+j*32+t]);og.replay()
        hist.append(rule.trace.clone())
    for p,a in checkpoint:assert torch.equal(p,a)
    rows=[]
    for j in range(8):
        for tag,src in [('same',j),('other',(j+1)%8),('zero',j)]:
            restore(checkpoint);rule.trace.copy_(hist[src]);active.fill_(float(tag!='zero'))
            rec=dict(seed=seed,topic=int(y[j*32]),tag=tag,initial=initial.tolist())
            for t in range(8):
                b.copy_(x[W+j*32+16+t]);g.replay()
                if t==0:
                    rec['first']=float(loss)
                    rec['top']=aux[1].topk(64,-1).indices.tolist()
                    rec['proposal']=aux[0].topk(64,-1).indices.tolist()
                    rec['gate']=float(aux[2].mean())
                if t in [0,7]:
                    eg.replay();rec['after'+str(t+1)]=ev.tolist()
            rows.append(rec)
    return rows
if __name__=='__main__':
    for s in range(80601,80617):
        p=f'counter_{s}.json'
        if not Path(p).exists():write(p,dict(rows=counter(s),hashes={f:sha(f) for f in ['counter.py','counter.md','train.py','inertia.py','streams.py']}))
        print(s,flush=True);clean()
