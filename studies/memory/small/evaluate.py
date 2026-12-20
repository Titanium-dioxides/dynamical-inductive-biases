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

@torch.no_grad()
def evaluate(d,age,mode,kind,smoke=False):
    ref=d/f'net_{age}.pt'
    f=torch.load(ref,map_location='cuda',weights_only=True)
    w=f['w']
    custom=(f['phase']==1 and mode=='native' and age not in (98304,192))
    if not custom:w=torch.full_like(w,1/3)
    dev=w.device
    per=1 if f['phase']==0 else C
    before=fingerprint(f['params']+[w])
    outcomes=[];margins=[];targets=[]
    for j,seed in enumerate(f['seeds']):
        p=[a[j*per:(j+1)*per] for a in f['params']]
        weight=w[j*per:(j+1)*per]
        history,suffix,query,y=battery(seed,kind,smoke)
        n=query.shape[0]
        assert np.array_equal(y[0],y[1,:,::-1])
        assert (y[:,:,0]!=y[:,:,1]).all()
        def replicate(a):
            return torch.as_tensor(a,device=dev,dtype=torch.long).unsqueeze(0).expand(per,*a.shape).contiguous()
        hist=replicate(history.reshape(2*n,64,4))
        gap=replicate(np.tile(suffix,(2,1,1)))
        prompt=replicate(np.tile(query,(2,1,1)).reshape(4*n,3))
        label=replicate(y)
        ask=lambda z:online(p,prompt,weight,1.,z.repeat_interleave(2,2),read=True,custom=custom).reshape(per,2,n,2,V)
        z=None
        for i in range(64):
            z,_=online(p,hist[:,:,i],weight,1.,z,custom=custom)
        reset=ask(torch.zeros_like(z))
        assert torch.equal(reset[:,0],reset[:,1])
        alt=ask(z.roll(n,2))
        ds=[v for v in DELAYS if v<=gap.shape[2]]
        preds=[];mg=[]
        for t in range(max(ds)+1):
            if t in ds:
                logits=ask(z)
                if t==0:assert torch.equal(alt,logits.flip(1))
                assert torch.isfinite(logits).all()
                preds.append(logits.argmax(-1))
                pick=lambda k:logits.gather(-1,k[...,None]).squeeze(-1)
                mg.append(pick(label)-pick(label.flip(1)))
            if t<max(ds): z,_=online(p,gap[:,:,t],weight,1.,z,custom=custom)
        outcomes.append(torch.stack(preds,1).cpu().numpy().astype('int8'))
        margins.append(torch.stack(mg,1).cpu().numpy())
        targets.append(y.astype('int8'))
    assert fingerprint(f['params']+[w])==before
    pred=np.stack(outcomes)
    label=np.stack(targets)[:,None,None]
    signed=(pred==label).astype(float)-(pred==label[:,:,:,:,:,::-1])
    primary=signed[:,:,[ds.index(t) for t in PRIMARY]].mean((0,2,3,4,5))
    print(d,age,mode,kind,'Y',np.round(primary*100,3),flush=True)
    dest=d/f'{age}_{mode}_{kind}.npz'
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,pred=pred,margin=margins,label=targets,seeds=f['seeds'],ds=ds,sha=before)
    tmp.replace(dest)
if __name__=='__main__':
    smoke='smoke' in sys.argv
    d=Path('smoke' if smoke else 'runs')/sys.argv[1]
    for age in ([160,256] if smoke else AGES):
        while not (d/f'net_{age}.pt').exists():time.sleep(12)
        for mode in (['native','equal'] if age in (160,90112) else ['native']):
            for kind in (['paired','natural','stagger','clean'] if age in (160,90112,131072) and mode=='native' else ['paired']):
                out=d/f'{age}_{mode}_{kind}.npz'
                if not out.exists():evaluate(d,age,mode,kind,smoke)
    print('Evaluation complete',flush=True)
