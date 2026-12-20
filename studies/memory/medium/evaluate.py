"""Frozen evaluation on independent paired streams. Does not call trainer."""
from dynamic import *
from endpoint import trials,DELAYS,PRIMARY
from cases import sample
from pathlib import Path
import hashlib,sys,time
AGES=[0,16384,32768,49152,65536,90112,98304,99328,102400,114688,131072]
def battery(seed,kind,small=False):
    if kind=='natural':
        h,y,q,s=sample(seed)
        # legacy generator has four scenes/step here, slice has the original size
        return h,s,q,y
    n=4 if small else 384
    parts=[trials(seed,k,n) for k in range(3)]
    h,s,q,y=[np.concatenate(a,axis=int(i in (0,3))) for i,a in enumerate(zip(*parts))]
    if kind=='stagger':
        rng=np.random.default_rng([552724,seed])
        # Insert the ordered writes into four sorted slots in the last 16 positions.
        # Surrounding events are about other topics so neither answer changes.
        for i in range(3*n):
            positions=np.sort(rng.choice(16,4,replace=False))
            old=h[:,i,-4:].copy()
            h[:,i,48:]=s[i,32:48]
            h[:,i,48+positions]=old
        s=s[:,:32]
    elif kind=='clean':
        rng=np.random.default_rng([378112,seed])
        for i in range(3*n):
            other=np.setdiff1d(np.arange(23,39),y[0,i])
            s[i,:,3]=rng.choice(other,len(s[i]))
        s=s[:,:32]
    return h,s,q,y

def fingerprint(p):
    h=hashlib.sha256()
    for a in p:h.update(a.detach().cpu().numpy())
    return h.hexdigest()

def load(d,tag,t):
    a=torch.load(d/f'{tag}_{t}.pt',map_location='cpu',mmap=True,weights_only=True)
    return {k:a[k] for k in ('seed','step','arms','alpha','params','w','phase')}
def get(f,arms):
    ids=[f['arms'].index(a) for a in arms]
    return [v[ids].cuda() for v in f['params']],f['w'][ids].cuda()
def write(path,**data):
    tmp=path.with_suffix('.temp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(path)

@torch.no_grad()
def evaluate(f,mode,kind,path,small=False):
    seed=f['seed']; custom=f['alpha']==1 and mode=='native'
    arms=[k for k in f['arms'] if not (custom and k=='P')]
    per=len(arms)
    p,w=get(f,arms)
    if not custom:w=torch.full_like(w,1/3)
    sparse=arms.index('F') if custom and 'F' in arms else None
    before=fingerprint(p+[w])
    hist,suffix,query,y=battery(seed,kind,small)
    n=len(query)
    assert np.array_equal(y[0],y[1,:,::-1])
    assert (y[:,:,0]!=y[:,:,1]).all()
    ds=[t for t in DELAYS if t<=suffix.shape[1]]
    preds=[];mg=[]
    # Split on history pairs; no extra history cache is carried into a query.
    for start in range(0,n,384):
        sl=slice(start,start+384)
        count=len(query[sl])
        def repeat(a):
            return torch.as_tensor(a,device='cuda',dtype=torch.long)[None].expand(per,*a.shape).contiguous()
        x=repeat(np.concatenate((hist[:,sl].reshape(2*count,64,4),np.tile(suffix[sl],(2,1,1))),1))
        prompt=repeat(np.tile(query[sl],(2,1,1)).reshape(4*count,3))
        label=repeat(y[:,sl])
        ask=lambda z:online(p,prompt,w,z.repeat_interleave(2,2),read=True).reshape(per,2,count,2,V)
        z=None;pr=[];ma=[]
        for j in range(x.shape[2]):
            z,_=online(p,x[:,:,j],w,z,sparse=sparse)
            if j-63 not in ds:continue
            logits=ask(z)
            if j==63:
                reset=ask(torch.zeros_like(z))
                assert torch.equal(reset[:,0],reset[:,1])
                assert torch.equal(ask(z.roll(count,2)),logits.flip(1))
            assert torch.isfinite(logits).all()
            pr.append(logits.argmax(-1))
            pick=lambda k:logits.gather(-1,k[...,None]).squeeze(-1)
            ma.append(pick(label)-pick(label.flip(1)))
        preds.append(torch.stack(pr,1).cpu().numpy().astype('int8'))
        mg.append(torch.stack(ma,1).cpu().numpy())
    assert fingerprint(p+[w])==before
    pred=np.concatenate(preds,3)
    margin=np.concatenate(mg,3)
    signed=(pred==y).astype(float)-(pred==y[:,:,::-1])
    primary=signed[:,[ds.index(t) for t in PRIMARY]].mean((1,2,3,4))
    print(seed,f['step'],mode,kind,arms,np.round(primary*100,3),flush=True)
    write(path,pred=pred,margin=margin,label=y.astype('int8'),seed=seed,ds=ds,arms=arms,sha=before)


