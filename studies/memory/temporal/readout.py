"""Forward-only evaluation in a new process. One sentence per call. No optimizer."""
from model import *
from pathlib import Path
import sys,hashlib
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
DELAYS=(0,1,2,4,8,16,32)
CONTROLS=['reset','swap','shuffle','no_fast','no_mid','no_slow','quiet']
def net(path):
    with np.load(path) as f:
        return [torch.as_tensor(f[f'w{i}'],device='cuda') for i in range(3+4*L)],torch.as_tensor(f['weights'],device='cuda')
def fingerprint(p,w):
    return hashlib.sha256(b''.join(a.cpu().numpy().tobytes() for a in p+[w])).hexdigest()
def expand(x):return x[None].expand(M,*x.shape)

def play(p,w,hist,gap,ques,probes=False):
    b=gap.shape[0]
    q=expand(ques.repeat(2,1,1).reshape(4*b,-1))
    def ask(state,weights=w):
        s=None if state is None else state.repeat_interleave(2,2)
        return advance(p,q,weights,s,read=True).reshape(M,2,b,2,V)
    a=None
    for t in range(hist.shape[2]):
        a=advance(p,expand(hist[:,:,t].reshape(b*2,T)),w,a)
    answers=[];extra=[]
    initial=a
    for j in range(max(DELAYS)+1):
        if j in DELAYS:
            z=ask(a)
            answers.append(z)
            if probes:
                swapped=a.reshape(L,M,2,b,3,H).flip(2).reshape_as(a)
                assert torch.equal(ask(swapped),z.flip(1))
                # same stored magnitudes, wrong channel assignment
                items=[ask(None),ask(swapped),ask(a.roll(53,-1))]
                for band in range(3):
                    v=a.clone();v[:,:,:,band]=0
                    items.append(ask(v))
                items.append(ask(initial*initial.new_tensor(RHOS)[None,None,None,:,None].pow(j)))
                extra.append(torch.stack(items))
        if j<max(DELAYS):
            a=advance(p,expand(gap[:,j].repeat(2,1)),w,a)
    answers=torch.stack(answers)
    assert torch.equal(answers[:,0,0],answers[:,0,1])
    return answers,torch.stack(extra) if extra else None

@torch.inference_mode()
def evaluate(seed,age,folder,b=256,probes=False,save=True):
    path=folder/f'net_{seed}_{age}.npz'
    p,w=net(path)
    assert all(not v.requires_grad for v in p+[w])
    before=fingerprint(p,w)
    paired_data=paired(seed+41612,b)
    both,single,gap,ques,y=[torch.as_tensor(x,device='cuda') for x in paired_data]
    ret=[];extra=[]
    for name,hist in [('order',both),('once',single)]:
        a,e=play(p,w,hist,gap,ques,probes)
        pred=a.argmax(-1)
        acc=(pred==y).float().mean((2,3,4))
        other=(pred==y.flip(0)).float().mean((2,3,4))
        print(name,seed,age,'own',np.round(acc[:,3].cpu().numpy(),3),'margin',np.round((acc-other)[:,3].cpu().numpy(),3),'fixed',np.round((acc-other)[:,2].cpu().numpy(),3),flush=True)
        ret.append(a)
        if e is not None:extra.append(e)
    assert fingerprint(p,w)==before
    if save:
        z=torch.stack(ret)
        def compact(v):
            own=v.gather(-1,y[...,None].expand(*v.shape[:-1],1)).squeeze(-1)
            other=v.gather(-1,y.flip(0)[...,None].expand(*v.shape[:-1],1)).squeeze(-1)
            return (v.argmax(-1).to(torch.int16).cpu().numpy(),(own-other).cpu().numpy())
        pred,margin=compact(z)
        alt,altmargin=compact(torch.stack(extra)) if extra else (np.empty(0),np.empty(0))
        np.savez_compressed(folder/f'scores_{seed}_{age}.npz',pred=pred,margin=margin,ablate=alt,altmargin=altmargin,controls=CONTROLS,
             choices=w.cpu().numpy(),seed=seed,age=age,targets=y.cpu().numpy(),digest=before,delays=DELAYS)
if __name__=='__main__':
    seed=int(sys.argv[1]);folder=Path(sys.argv[2]);ages=list(map(int,sys.argv[3:]))
    for age in ages:evaluate(seed,age,folder,probes=age==max(ages))
