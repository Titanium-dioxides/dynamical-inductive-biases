from stream import *
def verify():
    torch.manual_seed(71)
    m=Model().cuda()
    (tr,stay,panel,_),lens,perms=make(51851)
    assert len(tr)==1264
    a=0
    for j,n in enumerate(lens):
        for seq in [tr,stay]:
            x=seq[a:a+n].flatten(0,1)
            v=x[:,K]-V;q=x[:,K+1]-V-R
            assert (x[torch.arange(len(x)),torch.tensor(perms,device=device)[v,q]]==x[:,-1]).all()
        a+=n
    x=tr[278,:32]
    c,_=probe(m,x)
    u=torch.arange(8,device=device)//2
    assert torch.allclose(c[:,u[:,None]>u[None,:]].mean(),probe(m,x,False),atol=1e-6)
    base=m(x)
    errs=[]
    for alpha in [0.,.25,.7374,1.,1.25]:
        delta=torch.tensor(alpha-1,device=device)
        h=m.token(x[:,:-1])+m.pos
        ws=[]
        for j,b in enumerate(m.blocks):
            for f in (lambda z:b.selfatt(b.pre(z),m.mask),b.ff):
                z=h
                for w in ws[:2*j]:z=z+delta*(w-w.detach())
                w=f(z);ws.append(w);h=h+w
        z=F.linear(m.final(h[:,-1]),m.token.weight[:V])
        r=m(x,delta)
        assert torch.equal(z,r) and torch.equal(r,base)
        g=lambda out:torch.autograd.grad(F.cross_entropy(out,x[:,-1]),list(m.parameters()))
        errs.append(max(float((p-q).abs().max()) for p,q in zip(g(z),g(r))))
    assert max(errs)<2e-6
    # Compare gradients across internal reciprocal rescalings.
    with torch.no_grad():
        for j,b in enumerate(m.blocks):
            s=torch.exp2(((torch.arange(D,device=device)+j)%7-3).float())
            h=torch.cat([s,1/s,s])
            b.selfatt.qkv.weight.mul_(h[:,None]);b.selfatt.qkv.bias.mul_(h)
            b.selfatt.o.weight.div_(s[None,:])
            b.ff[0].weight.mul_(s);b.ff[0].bias.mul_(s);b.ff[1].weight.div_(s[None,:])
    ds=float((base-m(x)).detach().abs().max());dc=float((c-probe(m,x)[0]).abs().max())
    assert max(ds,dc)<1e-5
    print('gradient errors',errs,'scale logits and probe',ds,dc)
    # Verify CUDA-graph replay sees the live input batch and changing scalar.
    m=Model().cuda()
    eager=deepcopy(m)
    b=tr[0].clone()
    delta=torch.zeros((),device=device)
    graph,loss=setup(m,b,delta)
    cg,cv=capture(lambda:probe(m,b[::2],False))
    for k,d in [(1,0.),(317,-.7),(853,-.2)]:
        delta.fill_(d);b.copy_(tr[k])
        cg.replay();graph.replay()
        assert abs(float(cv-probe(eager,b[::2],False)))<1e-6
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=F.cross_entropy(eager(b,delta),b[:,-1])
        gr=torch.autograd.grad(z,list(eager.parameters()))
        diff=max(float((p.grad-v).abs().max()) for p,v in zip(m.parameters(),gr))
        print('replay',k,'gradient diff',diff)
        assert diff<1e-5
if __name__=='__main__':verify()
