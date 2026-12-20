"""An exploratory linear probe of a small trace subspace. No LM parameters change."""
from evaluate import get,write
from dynamic import *
from schedule import streams
@torch.no_grad()
def clock_test(f,path,smoke=False):
    out=path/'clock.npz'
    if out.exists():return
    seed=f['seed']
    n=24 if smoke else 384
    x=streams(seed+620032,n//4)[:,0].reshape(n,96,5)[:,:,:4]
    # Mark the visit predicate, with either synonym, irrespective of actor.
    count=np.cumsum((x[:,:,2]-17)//2==0,1)
    time=np.broadcast_to(np.arange(1,97),(n,96))
    y=[time%16,count%4,count%2]
    p,w=get(f,['E','F'])
    xb=torch.tensor(x,device='cuda',dtype=torch.long)
    vals=[]
    for arm,active in [(0,(1,1,1)),(1,(1,1,1)),(1,(0,1,1)),(1,(1,0,1)),(1,(1,1,0))]:
        z=None;features=[]
        pi=[a[arm:arm+1] for a in p]
        for i in range(96):
            z,_=online(pi,xb[None,:,i],w[arm:arm+1],z,sparse=0 if arm else None,enabled=active)
            features.append(z[SPARSE,0,:,2,H//2:H//2+3*K])
        vals.append(torch.stack(features,1).cpu().numpy())
    scores=[]
    split=n*2//3
    for v in vals:
        train=v[:split,:48].reshape(-1,3*K).astype(float)
        mu=train.mean(0);sd=train.std(0).clip(1.e-7)
        def transform(a):
            a=(a.reshape(-1,3*K)-mu)/sd
            return np.column_stack([a,np.ones(len(a))])
        X=transform(train)
        reg=np.diag([.001*len(train)]*(3*K)+[0.])
        Z=np.linalg.solve(X.T@X+reg,X.T)
        tasks=[]
        for label,classes in zip(y,(16,4,2)):
            beta=Z@np.eye(classes)[label[:split,:48].ravel()]
            bylen=[]
            for sl in [slice(0,48),slice(48,96)]:
                pred=(transform(v[split:,sl])@beta).argmax(-1)
                truth=label[split:,sl].ravel()
                bylen.append(np.mean([(pred[truth==i]==i).mean() for i in range(classes) if (truth==i).any()]))
            tasks.append(bylen)
        scores.append(tasks)
    write(out,score=scores,conditions=['E','F','noROT','noSHE','noREF'],tasks=['clock16','count4','parity'])
    print('clock and count probes',seed,flush=True)
