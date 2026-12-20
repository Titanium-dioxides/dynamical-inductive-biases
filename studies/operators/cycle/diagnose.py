"""Frozen online tests and temporary stop-gradient controls at fixed checkpoints."""
from model import *
from cases import sample,NPAIR,T0
from schedule import streams
from pathlib import Path
import time,hashlib,sys
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
root=Path('runs')
device='cuda' if torch.cuda.is_available() else 'cpu'
def ts(x):
    return torch.as_tensor(x,device=device,dtype=torch.long)
def stack(arr):
    return ts(np.stack(arr)).repeat_interleave(3,0)
def load(age):
    path=root/f'net_{D}_{age}.npz'
    with np.load(path) as z:
        p=[torch.tensor(z[f'w{i}'],device=device) for i in range(15)]
        w=torch.tensor(z['weights'],device=device)
    assert all(torch.isfinite(q).all() for q in p+[w])
    return p,w,hashlib.sha256(path.read_bytes()).hexdigest()
@torch.no_grad()
def memory(p,w,age):
    tensor=[stack(z) for z in zip(*(sample(s) for s in SEEDS))]
    x,y,q,g=tensor
    n=NPAIR*3
    prompt=q[:,None].expand(-1,2,-1,-1,-1).reshape(M,-1,3)
    target=y.reshape(M,2,n,2)
    def ask(state):
        return advance(p,prompt,w,state.repeat_interleave(2,2),read=True).reshape(M,2,n,2,V)
    out=dict(target=target.cpu().numpy())
    def record(z,name):
        assert torch.isfinite(z).all()
        pred=z.argmax(-1)
        pick=lambda k:z.gather(-1,k[...,None]).squeeze(-1)
        out[name]=pred.cpu().numpy().astype(np.int16)
        out['margin_'+name]=(pick(target)-pick(target.flip(1))).cpu().numpy()
        assert torch.equal(z[::3,0],z[::3,1])
    for test,theta in ([('base',ANGLE),('halt',0),('reverse',-ANGLE)] if age==AGES[-1] else [('base',ANGLE)]):
        state=None
        for i in range(T0):
            state=advance(p,x[:,:,:,i].reshape(M,-1,4),w,state,theta=theta)
        for d in range(33):
            if d in [0,2,4,8,12,16,20,24,28,32]:
                z=ask(state)
                record(z,test+str(d))
                if age==AGES[-1] and test=='base' and d in [0,32]:
                    assert torch.equal(ask(state.roll(n,2)),z.flip(1))
                    alt=state.clone()
                    alt[:,:,:,2,H//2:]=state[:,:,:,2,H//2:].roll(n,2)
                    record(ask(alt),'swap'+str(d))
                    record(ask(torch.zeros_like(state)),'reset'+str(d))
            if d<32:
                state=advance(p,g[:,:,d].repeat(1,2,1),w,state,theta=theta)
    return out
def gradients(p,w):
    # Fixed episodes. Delete only derivatives through earlier writes.
    raw=stack([streams(s+211115,12)[:,1] for s in SEEDS])
    W=p[5::4]
    for v in W:v.requires_grad_(True)
    filt=kernel(device)
    values=[]
    for y in raw.unbind(1):
        x=y[:,:,:,:T]
        records=[]
        grads=[]
        for block_history in [False,True]:
            import model
            fn=model.activity
            try:
                if block_history:model.activity=lambda a:fn(a).detach()
                pred=train_forward(p,x,w,filt)[0][:,:,:,2]
            finally:model.activity=fn
            if block_history:assert torch.equal(pred,ref)
            else:ref=pred.detach()
            e=F.cross_entropy(pred.flatten(0,2),y[:,:,:,3].reshape(-1),reduction='none').view(M,-1).mean(-1)
            grads.append(torch.stack([g.flatten(1) for g in torch.autograd.grad(e.sum(),W)],1))
        full,local=grads
        through=full-local
        assert torch.equal(full[::3],local[::3])
        norm=lambda a:a.norm(dim=-1)
        cos=lambda a,b:F.cosine_similarity(a,b,dim=-1)
        values.append(torch.stack([norm(full),norm(local),norm(through)/norm(full).clamp_min(1.e-12),cos(local,full),cos(local,through)],-1))
    for v in W:v.requires_grad_(False)
    return torch.stack(values).cpu().numpy()
@torch.no_grad()
def streamscores(p,w):
    rows=[]
    x=stack([streams(s+313115,128) for s in SEEDS])
    for k in (0,1):
        pred=[]
        for batch in x[:,:,k].split(4,dim=1):
            y=batch.flatten(1,2)
            z=train_forward(p,y[:,:,:,:4],w,kernel(device))[0][:,:,:,2]
            hit=(z.argmax(-1)==y[:,:,:,3]).float()
            nll=F.cross_entropy(z.flatten(0,2),y[:,:,:,3].reshape(-1),reduction='none').reshape_as(hit)
            pred.append(torch.stack([hit,nll],-1).mean(dim=(1,2)))
        rows.append(torch.stack(pred).mean(0))
    return torch.stack(rows,1).cpu().numpy()
def run():
    for age in AGES:
        dest=root/f'eval_{D}_{age}.npz'
        if dest.exists():continue
        while not (root/f'net_{D}_{age}.npz').exists():time.sleep(4)
        start=time.time()
        p,w,digest=load(age)
        out=memory(p,w,age)
        metrics=streamscores(p,w)
        grad=gradients(p,w)
        assert np.isfinite(grad).all()
        np.savez_compressed(dest,**out,grad=grad,stream=metrics,digest=digest,mix=w.cpu().numpy())
        print('score',D,age,'seconds',round(time.time()-start,2),'acc',metrics[:,0,0].reshape(-1,3).mean(0),'peak',torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('complete',D,flush=True)
if __name__=='__main__':run()
