"""Post-hoc audit on archived gate tables. NumPy only. No training or fitted probes."""
import csv
from pathlib import Path
import numpy as np

def step(s,t):
    a,b,x,p,q,r=s
    return [((a+1)%4,b,x,p,q,r),(a,(b+1)%4,x,p^(a%2),q,r),
            (a,b,(x+1)%4,p,q^(a%2),r^(b%2))][t]

def transition(z,g):
    i,j=z[...,0],z[...,1]
    a,b=g[:,0],g[:,1]
    i=i*(1-2*a)
    return np.stack([np.where(b,j,i),np.where(b,i,j)],axis=-1)

def stats(g):
    classes=[(0,)*6];index={classes[0]:0}
    states=[np.tile([5,2],(g.shape[1],1))]
    for idx,s in enumerate(classes):
        for t in range(3):
            nxt=step(s,t)
            if nxt not in index:
                index[nxt]=len(classes);classes.append(nxt)
                states.append(transition(states[idx],g[t]))
    assert len(classes)==512
    z=np.stack(states)
    for t in range(3):
        assert np.array_equal(transition(z,g[t]),z[[index[step(s,t)] for s in classes]])
    order=np.array(classes)[:,3]
    def score(arr):
        U,I=np.unique(arr.reshape(512,-1),axis=0,return_inverse=True)
        I=I.ravel()
        a,b=[np.bincount(I[order==k],minlength=len(U)) for k in range(2)]
        return len(U),np.maximum(a,b).sum()/512
    count,cap=score(z)
    singles=sum(score(z[:,i])[1]==1 for i in range(z.shape[1]))
    return count,cap,singles

def run():
    rows=[]
    for part in range(3):
        for folder,age,arms in [('runs',4096,[(4,'oblique'),(5,'frozen')]),
                                ('mixtures',1536,[(0,'three'),(5,'three_frozen')])]:
            with np.load(Path(folder)/str(part)/f'eval_{age}.npz') as ev:
                for j in range(3):
                    for arm,name in arms:
                        g=ev['gates'][j,arm].astype(int)
                        if folder=='mixtures':g=g[:,32:]
                        n,cap,one=stats(g)
                        target=ev['target'][j,4,384:,3]
                        pred=ev['base'][j*6+arm,4,384:,3]
                        both=(pred==target).reshape(2,-1).all(0).mean()
                        rows.append(dict(seed=92601+part*3+j,rule=name,steps=age,oblique_pairs=g.shape[1],
                            distinct=n,optimal_uniform_order=cap,sufficient_single_pairs=one,both256=both))
    with open('capacity_audit.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:print(*r.values())
if __name__=='__main__':run()
