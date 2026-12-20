"""Local counterfactuals. Only baseline updates survive; no held-out data set the graph."""
from train import *
def one(seed,dev,gen):
    torch.manual_seed(seed)
    net=m.Model().eval()
    opt=torch.optim.AdamW(net.parameters(),lr=LR,betas=(.9,.98),weight_decay=DECAY,foreach=True)
    groups=[Channels(items,'dynamic',seed*111+d) for d,items in params(net).items()]
    data=pack('train',np.random.default_rng(seed+780),STEPS*16)
    batches=list(zip(*(t.split(16) for t in data)))
    records=[]
    for j,(x,ins,y) in enumerate(batches):
        query=(j>0 and j%WINDOW==0)
        if query:
            for ch in groups:ch.refresh(seed,True)
            tests=[(x,ins,y),dev[j//8-1],gen[j//8-1]]
            xx,ii,yy=[torch.cat(p) for p in zip(*tests)]
            @torch.no_grad()
            def losses():
                z=net(xx,ii)
                return np.array([float(ce(h,t)) for h,t in zip(z.split(16),yy.split(16))])
            before=losses()
        opt.zero_grad(set_to_none=True)
        ce(net(x,ins),y).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        with torch.no_grad():
            for ch in groups:
                ch.watch()
                ch.difference=0.
            opt.step()
            if not query:continue
            reference=[ch.stack() for ch in groups]
            base=losses()
            def put(ch,weights):
                for z,(_,p,tr) in zip(weights.unbind(),ch.items):
                    p.copy_(z.T if tr else z)
            for arm,rho in [('common',RHO),('contrast',-RHO)]:
                for ch,w in zip(groups,reference):
                    put(ch,ch.anchor-share(ch.anchor-w,ch.edge,rho))
                change=losses()
                for k,split in enumerate(['train','dev','gen']):
                    records.append(dict(seed=seed,step=j+1,arm=arm,split=split,before=before[k],
                        independent=base[k],edited=change[k],extra_drop=base[k]-change[k]))
            for ch,w in zip(groups,reference):put(ch,w)
            assert np.array_equal(losses(),base)
    return records
if __name__=='__main__':
    torch.set_num_threads(2)
    rng=np.random.default_rng(547926)
    def get(k):return list(zip(*(t.split(16) for t in pack(k,rng,23*16))))
    dev,gen=get('dev'),get('gen')
    records=[]
    for seed in range(5271,5279):
        records+=one(seed,dev,gen)
        print(seed,flush=True)
        save('local',records)
