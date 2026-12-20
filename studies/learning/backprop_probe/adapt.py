"""One-step causal test. Same pre-update function, normalized attention-only SGD."""
from balance import *
from collections import Counter
import copy
F=torch.nn.functional
torch.set_num_threads(2)

def tasks():
    names=Counter()
    verbs=Counter()
    for x,y,_ in m.rows('train'):
        w=x.split()
        if len(w)==4 and w[0].istitle() and w[2].istitle() and '. agent' in y and '. theme' in y:
            names.update([w[0],w[2]])
            verbs.update([(w[1],y.split()[0])])
    rng=np.random.default_rng(8638)
    pool=[s for s,n in names.most_common(48)]
    vs=[v for v,n in verbs.most_common(24)]
    v=m.vocab()
    for trial in range(8):
        seq=rng.permutation(pool)
        a=seq[:8]
        b=np.roll(a,1)
        def batch(src,dst,offset):
            x=[];y=[]
            for j,s in enumerate(src):
                form,stem=vs[order[offset+j]]
                x.append([v[s],v[form],v[seq[16+offset+j]],v['.']])
                y.append([m.BOS]+[v[w] for w in (stem+' . agent ( x _ 1 ,').split()])
            return torch.tensor(x),torch.tensor(y),torch.tensor([v[s] for s in dst])
        order=rng.permutation(len(vs))
        yield (batch(a,b,0),batch(a,b,8),batch(seq[8:16],seq[8:16],16))

def stats(net,blocks):
    st=net.state_dict()
    return np.mean([stat(*factors(st,b,k))['corr'] for k in ('vo','qk') for b in blocks])

def run(net,batches):
    x,inp,target=[torch.cat(z) for z in zip(*batches)]
    def logits():
        return net(x,inp)[:,-1]
    def scores(z):
        return F.cross_entropy(z,target,reduction='none').reshape(3,8).mean(1)
    # V/O and Q/K only. No embedding, output vocabulary or FFN gradients.
    params=[p for name,p in net.named_parameters() if any(name.startswith(b+'.') for b in BLOCKS)]
    z=logits()
    losses=scores(z)
    g=torch.autograd.grad(losses[0],params)
    norm2=sum(t.square().sum() for t in g)
    with torch.no_grad():
        backup=[p.clone() for p in params]
        for p,t in zip(params,g):
            p.add_(t,alpha=-.1/float(norm2))
        gain=losses.detach()-scores(logits())
        for p,old in zip(params,backup):p.copy_(old)
    return z.detach(),dict(learn=float(gain[0]),transfer=float(gain[1]),other=float(gain[2]),
                           relative=float(gain[1]/gain[0]),norm=float(norm2.sqrt()))

if __name__=='__main__':
    data=[]
    packs=list(tasks())
    for seed,step,st in snapshots():
        if step!=6000:continue
        refs=[]
        for arm,power in [('trained',0),('balanced',1),('inverse',-2)]:
            net=m.Model().eval()
            net.load_state_dict(st)
            if power:change(net,power)
            corr=stats(net,BLOCKS)
            for trial,batches in enumerate(packs):
                z,metrics=run(net,batches)
                if arm=='trained':refs.append(z)
                err=float((refs[trial]-z).abs().max())
                assert err<.001
                data.append(dict(seed=seed,trial=trial,arm=arm,err=err,corr=corr,**metrics))
        print(seed,flush=True)
    save('adapt',data)
