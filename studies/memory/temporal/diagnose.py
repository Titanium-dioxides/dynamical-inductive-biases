"""Exploratory tests on the same frozen models after the primary design was fixed."""
from readout import *
from analysis import ci,save

@torch.inference_mode()
def inspect(seed,age=24576):
    p,w=net(Path(f'runs/net_{seed}_{age}.npz'))
    b=256
    h,s,g,q,y=[torch.as_tensor(x,device='cuda') for x in paired(seed+41612,b)]
    items=[]
    # Two identical distractor events include both candidate objects, assigned to other people.
    alt=g[:,:2].clone()
    alt[:,:,4]=y[0]
    for name,events in [('order',h),('once',s)]:
        r=None
        for i in range(events.shape[2]):r=advance(p,expand(events[:,:,i].reshape(2*b,T)),w,r)
        for i in range(2):r=advance(p,expand(alt[:,i].repeat(2,1)),w,r)
        scores=advance(p,expand(q.repeat(2,1,1).reshape(b*4,4)),w,r.repeat_interleave(2,2),read=True)
        a=scores.argmax(-1).reshape(M,2,b,2)
        hit=(a==y).float().mean((1,2,3))
        rev=(a==y.flip(0)).float().mean((1,2,3))
        for m in range(M):items.append(dict(seed=seed,probe=name+'_candidate_repeat',mode=MODES[m],layer=0,value=float(hit[m]-rev[m])))
    # Reuse of recently active channels. Same surface cue except for actor identity.
    e=h[0,:,0]
    state=advance(p,expand(e),w)
    for name in ('same','other'):
        cue=q[:,0].clone()
        if name=='other':cue[:,2]=q[:,1,2]
        states=[]
        for prev in (None,state):
            _,act=advance(p,expand(cue),w,prev,read=True,observe=True)
            chosen=state[:,:,:,0,:].topk(H//8,dim=-1).indices
            top=act.topk(H//8,dim=-1).indices
            overlap=(chosen[...,None]==top.unsqueeze(-2)).any(-1).float().mean((-1,-2))
            states.append(overlap)
        for l in range(L):
            for m in range(M):
                for k,v in [('raw',states[1]),('delta',states[1]-states[0])]:
                    items.append(dict(seed=seed,probe='reuse_'+name+'_'+k,mode=MODES[m],layer=l+1,value=float(v[l,m])))
    return items
if __name__=='__main__':
    data=sum([inspect(s) for s in range(85101,85113)],[])
    save('probe_seeds',data)
    groups={}
    for row in data:groups.setdefault((row['probe'],row['mode'],row['layer']),[]).append(row['value'])
    results=[dict(probe=probe,mode=m,layer=l,**ci(v)) for (probe,m,l),v in groups.items()]
    for m in MODES:
        for l in range(1,L+1):
            d=np.array(groups['reuse_same_delta',m,l])-groups['reuse_other_delta',m,l]
            results.append(dict(probe='selective_reuse',mode=m,layer=l,**ci(d)))
    save('probes',results)
