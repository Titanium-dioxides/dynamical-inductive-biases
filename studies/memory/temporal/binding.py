"""Post-hoc, frozen inference only. Fixed object order with six person permutations."""
from itertools import permutations
from readout import *
from analysis import save,ci

def triads(seed,b):
    rng=np.random.default_rng(98711+seed)
    actors=rng.random((b,K)).argsort(-1)+N
    obj=rng.random((b,K)).argsort(-1)+O
    perms=np.array(list(permutations(range(3))))
    h=np.zeros((6,b,5,T),dtype=int)
    h[:,:, :,1]=rng.integers(FORM,FORM+4,(b,5))
    h[:,:,:,3]=rng.integers(R,R+4,(b,1))
    h[:,:,:,4]=obj[:,:5]
    h[:,:,:3,2]=actors[:,perms].transpose(1,0,2)
    h[:,:,3:,2]=actors[:,3:5]
    q=np.zeros((b,3,4),int)
    q[:,:,1]=rng.integers(FORM,FORM+4,(b,3))
    q[:,:,2]=actors[:,:3]
    q[:,:,3]=R+(h[0,:,0,3,None]-R+1)%4
    y=obj[:,perms.argsort(-1)].transpose(1,0,2)
    assert (np.sort(y,axis=0)==np.repeat(np.sort(obj[:,:3])[:,None,:],3,axis=1).transpose(2,0,1).repeat(2,axis=0)).all()
    assert (h[:,:,:,4]==h[0,:,:,4]).all()
    assert (h[:,:,3:]==h[0,:,3:]).all()
    for i in range(3):
        assert (np.take_along_axis(y,perms[:,None,i:i+1],axis=2)[:,:,0]==h[:,:,i,4]).all()
    return h,q,y

@torch.inference_mode()
def probes(seed,b=256):
    p,w=net(Path(f'runs/net_{seed}_24576.npz'))
    digest=fingerprint(p,w)
    rows=[]
    def log(tag,j,metric,v):
        for m,mode in enumerate(MODES):
            rows.append(dict(seed=seed,probe=tag,delay=j,metric=metric,mode=mode,value=float(v[m])))
    h,q,y=[torch.as_tensor(x,device='cuda') for x in triads(seed,b)]
    a=None
    for t in range(5):
        a=advance(p,expand(h[:,:,t].reshape(-1,T)),w,a)
        if t in [2,4]:
            r=advance(p,expand(q.repeat(6,1,1).reshape(-1,4)),w,a.repeat_interleave(3,2),read=True)
            pred=r.argmax(-1).reshape(M,6,b,3)
            hit=pred==y
            log('triad',t-2,'acc',hit.float().mean((1,2,3)))
            log('triad',t-2,'all3',hit.all(-1).float().mean((1,2)))
            log('triad',t-2,'all18',hit.all(-1).all(1).float().mean(1))
            for i in range(3):
                mask=(h[:,:,i,4,None]==y)
                log('triad',t-2,'position'+str(i+1),hit[:,mask].float().mean(1))
    h,_,g,q,y=[torch.as_tensor(x,device='cuda') for x in paired(seed+41612,b)]
    a=None
    for t in range(6):
        x=h[:,:,t].reshape(-1,T) if t<4 else g[:,t-4].repeat(2,1)
        a=advance(p,expand(x),w,a)
        if t in [3,5]:
            for mask in range(8):
                v=a.clone()
                for l in range(L):
                    if mask & (1<<l): v[l]=a[l].roll(b,1)
                r=advance(p,expand(q.repeat(2,1,1).reshape(-1,4)),w,v.repeat_interleave(2,2),read=True)
                pred=r.argmax(-1).reshape(M,2,b,2)
                score=(pred==y).float()-(pred==y.flip(0)).float()
                tag='swap_'+(''.join(str(l+1) for l in range(L) if mask&(1<<l)) or 'none')
                log(tag,t-3,'D',score.mean((1,2,3)))
                if mask==0:base=pred
                if mask==7:assert torch.equal(base.flip(1),pred)
    assert fingerprint(p,w)==digest
    return rows

if __name__=='__main__':
    rows=sum([probes(s) for s in range(85101,85113)],[])
    save('binding_seeds',rows)
    groups={}
    for r in rows:
        k=tuple(r[f] for f in ('probe','delay','metric','mode'))
        groups.setdefault(k,[]).append(r['value'])
    out=[dict(probe=t,delay=j,metric=k,mode=m,**ci(v)) for (t,j,k,m),v in groups.items()]
    save('binding',out)
