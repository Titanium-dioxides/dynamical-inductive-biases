"""Frozen checkpoints for mechanistic checks. No optimization or model selection."""
from dynamic import *
from endpoint import trials
from schedule import streams
from pathlib import Path
import time,sys
def vec(x):return x.flatten(1)
def align(a,b):return F.cosine_similarity(vec(a),vec(b))
def to(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
def batch_input(data,m):return to(data).unsqueeze(0).expand(m,*data.shape).contiguous()

def gradients(p,w,data,custom):
    m=len(w)
    pp=[a.detach().requires_grad_() for a in p]
    acc=[]
    kernels=operators('cuda')
    for batch in data:
        y=batch_input(batch,m)
        group=(y[:,:,:,2]-17)//2
        gs=[]
        for cut in (False,True):
            logits=forward(pp,y[:,:,:,:4],w,kernels,1.,custom,cut=cut)[0]
            if cut:assert torch.equal(orig,logits)
            else:orig=logits.detach()
            loss=F.cross_entropy(logits[:,:,:,2].reshape(-1,V),y[:,:,:,3].reshape(-1),reduction='none').view(m,-1)
            def grad(obj,retain=False):
                return torch.autograd.grad(obj.sum(),pp[5::4],retain_graph=retain)
            if not cut:
                for k in range(3):
                    mask=(group.flatten(1)==k)
                    gs.append(grad((loss*mask).sum(1)/mask.sum(1),True))
            gs.append(grad(loss.mean(1)))
        a=[]
        for i,(u,v,r,g,q) in enumerate(zip(*gs)):
            a.append(torch.stack([align(u,v),align(u,r),align(v,r),align(g,q),
                vec(g-q).norm(dim=1)/vec(g).norm(dim=1).clamp_min(1.e-12),
                vec(g).norm(dim=1)/vec(pp[5+4*i]).norm(dim=1)],-1))
        acc.append(torch.stack(a,1))
    return torch.stack(acc).mean(0).detach().cpu().numpy()

def matching(act,norm,seed):
    # Match the selected pairs by 4x4 bins of mean activity and output norm.
    m,l,h,c=act.shape
    assert h==3 and c==H//2
    rng=np.random.default_rng(seed+581003)
    selected=np.zeros_like(act,dtype=bool)
    control=np.zeros_like(selected)
    rank=lambda x: x.argsort().argsort()*4//len(x)
    for i in range(m):
        for j in range(l):
            u=act[i,j]
            x=rank(u.mean(0));y=rank(norm[i,j])
            for k in range(3):
                take=np.argsort(u[k]-u.mean(0))[-10:]
                selected[i,j,k,take]=True
                available=~selected[i,j,k]
                for pos in rng.permutation(take):
                    cost=(x-x[pos])**2+(y-y[pos])**2+rng.random(c)*.01
                    idx=np.argmin(np.where(available,cost,np.inf))
                    available[idx]=False
                    control[i,j,k,idx]=True
    assert not (selected&control).any()
    assert np.all(selected.sum(-1)==10) and np.all(control.sum(-1)==10)
    return np.stack((selected,control))

@torch.no_grad()
def locate(p,w,data,custom,seed):
    m=len(w)
    base,corr=operators('cuda')
    u=data.reshape(-1,S,5)
    x=batch_input(u[:,:,:4],m)
    _,b,s,t=x.shape
    h=tokens(p,x.reshape(m,b*s,t))
    topics=(x[0,:,:,2].flatten()-17)//2
    # Pairs matched exactly on lag, predicate and location in the same scene.
    pairs=[]
    for delay in (1,2,3,4,6,8,12,16):
        ok=(u[:,delay:,2:4]==u[:,:-delay,2:4]).all(-1)
        same=u[:,delay:,1]==u[:,:-delay,1]
        ix=np.arange(b*S).reshape(b,S)[:,delay:]
        a,both=[ix[ok&flag] for flag in (same,~same)]
        if len(a) and len(both):pairs.append((delay,to(a),to(both)))
    assert pairs
    acts=[];norms=[];reuse=[]
    for l in range(L):
        h,a,v=block(p,l,h)
        q=activity(a).reshape(m,b,s,H).transpose(1,2).contiguous()
        coeff=(w[:,l,:,None,None]*base).sum(1)
        tr=torch.bmm(coeff,q.reshape(m,s,-1)).reshape(m,s,b,H)
        if custom:
            tr[:, :, :, H//2:].view(-1,C,s,b,H//2)[:,3:]+=corrections(q,corr)
        gated,_=gate(a,tr.transpose(1,2).reshape(m,b*s,H))
        h=h+torch.bmm(gated.reshape(m,b*s*t,H),v).reshape(m,b*s,t,D)
        size=v.norm(dim=2)
        norms.append(size.view(m,-1,2).mean(-1))
        overlap=[]
        for source in (a,gated):
            score=source[:,:,3].abs()*size[:,None]
            ix=score.topk(38,dim=2).indices
            use=torch.zeros_like(score,dtype=torch.bool).scatter_(2,ix,True)
            vals=[]
            for delay,aa,bb in pairs:
                def jacc(indices):
                    n=(use[:,indices]&use[:,indices-delay]).sum(-1)
                    return (n/(76-n)).mean(1)
                vals.append(jacc(aa)-jacc(bb))
            overlap.append(torch.stack(vals).mean(0))
        reuse.append(torch.stack(overlap,-1))
        acts.append(torch.stack([score[:,topics==k].mean(1).view(m,-1,2).mean(-1) for k in range(3)],1))
    selected=matching(torch.stack(acts,1).cpu().numpy(),torch.stack(norms,1).cpu().numpy(),seed)
    return selected,torch.stack(reuse,1).cpu().numpy(),np.array([(d,len(a),len(v)) for d,a,v in pairs])

@torch.no_grad()
def exchange(p,w,custom,seed,selection):
    # Fixed independent localization and test sets. Same masks are reused after withdrawal.
    m=len(w)
    parts=[trials(seed+925082,k,n=96) for k in range(3)]
    h,s,q,y=[np.concatenate(a,axis=int(i in (0,3))) for i,a in enumerate(zip(*parts))]
    n=len(q)
    seq=batch_input(np.concatenate([h.reshape(2*n,64,4),np.tile(s[:,:16],(2,1,1))],1),m)
    prompt=batch_input(np.tile(q,(2,1,1)).reshape(4*n,3),m)
    truth=batch_input(y,m)
    def score(z):
        a=online(p,prompt,w,1.,z.repeat_interleave(2,2),read=True,custom=custom).argmax(-1).reshape(m,2,n,2)
        signed=(a==truth).float()-(a==truth.flip(1)).float()
        return signed.reshape(m,2,3,96,2).mean((1,3,4))
    z=None;records=[]
    for t in range(80):
        z,_=online(p,seq[:,:,t],w,1.,z,custom=custom)
        if t+1 in (64,68,72,80):
            donor=z.roll(1,2)
            scores=[score(z)]
            for masks in selection:
                for topic in range(3):
                    mask=to(masks[:,:,topic]).bool().transpose(0,1).repeat(1,1,2)[:,:,None,None]
                    scores.append(score(torch.where(mask,donor,z)))
            records.append(torch.stack(scores,1))
    return torch.stack(records,1).cpu().numpy()

def probe(d,t,smoke):
    f=torch.load(d/f'net_{t}.pt',map_location='cuda',weights_only=True)
    custom=f['phase']==1 and f['alpha']==1
    rows=[]
    for i,seed in enumerate(f['seeds']):
        if smoke and i>0:break
        p=[x[i*C:i*C+C] for x in f['params']]
        w=f['w'][i*C:i*C+C]
        data=streams(seed+101503,16)[:,1]
        sel,reuse,counts=locate(p,w,data,custom,seed)
        grad=gradients(p,w,data[:2 if smoke else 8],custom)
        audit=sel
        if t in (256,98304,131072):
            with np.load(d/('probe_160.npz' if smoke else 'probe_90112.npz')) as z:audit=z['sel'][i]
        swaps=exchange(p,w,custom,seed,audit)
        rows.append((sel,reuse,counts,grad,swaps))
    out=dict(zip(('sel','reuse','counts','grad','swaps'),map(np.stack,zip(*rows))))
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez_compressed(d/f'probe_{t}.npz',**out)
    print('mechanism',str(d),t,'ok',flush=True)
if __name__=='__main__':
    smoke='smoke' in sys.argv
    d=Path('smoke' if smoke else 'runs')/sys.argv[1]
    for t in ([160,256] if smoke else [32768,65536,90112,98304,131072]):
        while not (d/f'net_{t}.pt').exists():time.sleep(15)
        if not (d/f'probe_{t}.npz').exists():probe(d,t,smoke)
