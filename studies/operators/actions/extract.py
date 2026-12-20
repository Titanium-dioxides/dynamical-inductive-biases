from pathlib import Path
from dynamic import *
from geometry import ARMS,K,M,history,check,transform
import csv
ROOT=Path('../medium/runs')
SEEDS=list(range(94101,94107))
@torch.no_grad()
def features(seed):
    ck=torch.load(ROOT/str(seed)/'main_131072.pt',map_location='cpu',weights_only=True,mmap=True)
    assert ck['seed']==seed and ck['step']==131072
    i=ck['arms'].index('E')
    p=[v[i:i+1].cuda() for v in ck['params']]
    # Local encoding of all 16 possible events. No earlier words or history.
    x=torch.tensor([[0,1+j,17,23+k] for j in range(4) for k in range(4)],device='cuda')[None]
    h=tokens(p,x)
    for l in range(L):
        h,a,v=block(p,l,h)
        if l==3:lower=activity(a)[0,:,H//2:]
        h,_=add(h,a,v,h.new_zeros((1,16,H)))
    top=F.layer_norm(h,(D,))[0,:,1].view(4,4,D)
    assert torch.allclose(top,top[:,:1].expand_as(top),atol=1.e-4)
    return lower,top[:,0]

def ridge(x,y,c):
    flat=x.flatten(0,1).double()
    mu=flat.mean(0)
    sd=flat.std(0).clamp_min(1e-7)
    def encode(z):
        t=(z.flatten(0,1).double()-mu)/sd
        return torch.cat((t,torch.ones_like(t[:,:1])),1)
    X=encode(x)
    reg=.001*len(X)*torch.eye(X.size(1),device=x.device,dtype=X.dtype)
    reg[-1,-1]=0
    beta=torch.linalg.solve(X.T@X+reg,X.T@F.one_hot(y.flatten(),c).double())
    return lambda z:(encode(z)@beta).argmax(1)

@torch.no_grad()
def probes(seed,low,top,writer):
    rng=np.random.default_rng([145,seed])
    key=torch.tensor(rng.integers(0,4,(768,96)),device='cuda')
    val=torch.tensor(rng.integers(0,4,(768,96)),device='cuda')
    q=low[4*key+val][:,:,:2*K]
    angles=(math.pi*torch.tanh(top[:,0]/2))[key]
    z=history(q.expand(M,-1,-1,-1),angles.expand(M,-1,-1))
    t=torch.arange(1,97,device='cuda')[None].expand_as(key)
    tests=[('clock16',t,16),('clock7',t,7),('parity',t,2),('count4',(key==0).long().cumsum(1),4),('sum4',key.cumsum(1),4)]
    for i,arm in enumerate(ARMS):
        for name,target,c in tests:
            y=target%c
            fn=ridge(z[i,:512,:48],y[:512,:48],c)
            for j in [0,48]:
                pred=fn(z[i,512:,j:j+48])
                label=y[512:,j:j+48].flatten()
                acc=torch.stack([(pred[label==k]==k).float().mean() for k in range(c)]).mean()
                writer.writerow([seed,arm,name,j+1,c,acc.item()])
if __name__=='__main__':
    check()
    transform.freq=torch.arange(1,7,device='cuda',dtype=torch.float32)
    with open('probes.csv','x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('seed arm task first classes balanced'.split())
        for seed in SEEDS:
            low,top=features(seed)
            torch.save((low.cpu(),top.cpu()),f'features_{seed}.pt')
            probes(seed,low,top,writer)
            f.flush()
            print('frozen features and probes',seed,flush=True)
