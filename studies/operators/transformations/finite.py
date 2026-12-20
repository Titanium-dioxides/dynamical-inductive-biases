"""Exhaustive order check for the exact signed-permutation arms, under FP32 inference."""
from test_ops import *
from collections import deque
import csv
def transition(s,t):
    a,b,x,ab,ax,bx=s
    if t==0:return ((a+1)%4,b,x,ab,ax,bx)
    if t==1:return (a,(b+1)%4,x,ab^(a%2),ax,bx)
    return (a,b,(x+1)%4,ab,ax^(a%2),bx^(b%2))
def catalogue():
    origin=(0,)*6
    seq=[origin];ids={origin:0};parent=[None];depth=[0]
    for i,s in enumerate(seq):
        for t in range(3):
            u=transition(s,t)
            if u not in ids:
                ids[u]=len(seq);seq.append(u);parent.append((i,t));depth.append(1+depth[i])
    assert len(seq)==512
    target=np.array([[s[0]%2,s[0],s[3]] for s in seq])
    return seq,ids,parent,target,depth
def ceiling(state,target):
    data=state.reshape(len(target),-1)
    unique,inv=np.unique(data,axis=0,return_inverse=True)
    inv=inv.ravel()
    ceilings=[]
    for k in range(3):
        hist=np.zeros((len(unique),4),int)
        np.add.at(hist,(inv,target[:,k]),1)
        ceilings.append(hist.max(1).sum()/len(data))
    return len(unique),ceilings
@torch.no_grad()
def run(age):
    p,g0=loadnet(age)
    h,a,v,raw=front(p,base_tokens(device))
    A,b=table(getg(raw,g0))
    matrices=A.cpu().numpy()
    seq,ids,parent,y,depth=catalogue()
    states=np.zeros((M,len(seq),P,2),np.float32)
    states[:,0]=[.625,.25]
    for k in range(1,len(seq)):
        i,t=parent[k]
        states[:,k]=(matrices[:,t]@states[:,i,:,:,None])[...,0]
    selected=np.array([j for j in range(M) if j%C>=2])
    # Check closure, including all non-tree transitions.
    for t in range(3):
        nxt=[ids[transition(s,t)] for s in seq]
        got=(matrices[selected,None,t]@states[selected,:,:,:,None])[...,0]
        assert np.array_equal(got,states[selected][:,nxt])
    states[:]=np.where((np.arange(M)%C>=2)[:,None,None,None],states,0)
    z=read(p,h,a,v,torch.tensor(states,device=device))
    pred=decisions(z)[:,:,1:].cpu().numpy()
    top=z[:,:,8:10].sort(-1).values
    margin=(top[:,:,1]-top[:,:,0]).min(1).values.cpu().numpy()
    out=[]
    for j in selected:
        n,u=ceiling(states[j],y)
        good=(pred[j]==y)
        out.append(dict(seed=SEEDS[j//C],rule=RULES[j%C],age=age,unique=n,classes=len(seq),
            shortest_max=max(depth),parity_ceiling=u[0],mod4_ceiling=u[1],order_ceiling=u[2],
            parity=good[:,0].mean(),mod4=good[:,1].mean(),order=good[:,2].mean(),
            errors=int((~good[:,2]).sum()),min_gap=float(margin[j])))
    print('verified',age,'classes',len(seq),'oblique order errors',[r['errors'] for r in out if r['rule']=='oblique'],flush=True)
    return out
if __name__=='__main__':
    rows=[]
    for age in [0,512,2048,STEPS]:
        while age and not (root/f'net_{age}.npz').exists():time.sleep(3)
        rows+=run(age)
        with open(root/'finite.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('complete')
