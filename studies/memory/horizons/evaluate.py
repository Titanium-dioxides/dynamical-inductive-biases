from model import *
from trials import *
from schedule import sha
import json,sys,time
from pathlib import Path
import hashlib
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
PROBES=['reset','swap','roll','fast','mid','slow','L1','L2','L3']

def load(path):
    with np.load(path) as ck:
        return [torch.as_tensor(ck[f'w{i}'],device='cuda') for i in range(15)],torch.as_tensor(ck['weights'],device='cuda')
def digest(p,w):
    return hashlib.sha256(b''.join(a.cpu().numpy().tobytes() for a in p+[w])).hexdigest()
def expand(x):
    return x[None].expand(M,-1,-1)

@torch.inference_mode()
def evaluate(seed,age,out=Path('runs')):
    start=time.monotonic()
    ck=out/f'net_{seed}_{age}.npz'
    p,w=load(ck)
    assert all(not a.requires_grad for a in p+[w])
    before=digest(p,w)
    a,rep,once,suffix,hard,q,y=[torch.as_tensor(x,device='cuda') for x in trials(seed)]
    b=len(q)
    def play(s):
        z=None
        for i in range(s.shape[2]):
            z=advance(p,expand(s[:,:,i].reshape(-1,T)),w,z)
        return z
    z=play(a)
    states=torch.cat([z,z,play(rep),play(once)],dim=2)
    tail=torch.stack([suffix,hard,suffix,suffix])[:,None].expand(-1,2,-1,-1,-1)
    queries=q.repeat(2,1,1).reshape(-1,3)
    query=expand(queries.repeat(4,1))
    altp=[k[-1:] for k in p]
    def read(s):
        return advance(altp,queries[None],w[-1:],s.repeat_interleave(2,2),read=True).reshape(2,b,2,V)
    baseline=[];alts=[];margins=[]
    for j in range(33):
        if j in DELAYS:
            raw=advance(p,query,w,states.repeat_interleave(2,2),read=True).reshape(M,4,2,b,2,V)
            assert torch.equal(raw[0,:,0],raw[0,:,1])
            pred=raw.argmax(-1)
            baseline.append(pred)
            def pick(idx):
                return raw.gather(-1,idx[None,None,...,None].expand(*raw.shape[:-1],1)).squeeze(-1)
            margins.append(pick(y)-pick(y.flip(0)))
            if age==AGES[-1]:
                v=states[:,-1:,:2*b]
                base=read(v)
                assert torch.allclose(base,raw[-1,0],atol=2e-4,rtol=1e-4)
                rev=v.roll(b,2)
                reset=read(torch.zeros_like(v))
                swap=read(rev)
                assert torch.equal(swap,base.flip(0)) and torch.equal(reset[0],reset[1])
                changed=[reset,swap,read(v.roll(53,-1))]
                for k in range(3):
                    x=v.clone();x[:,:,:,k]=rev[:,:,:,k]
                    changed.append(read(x))
                for k in range(3):
                    x=v.clone();x[k]=rev[k]
                    changed.append(read(x))
                alts.append(torch.stack([base]+changed).argmax(-1))
        if j<32:states=advance(p,expand(tail[:,:,:,j].reshape(-1,T)),w,states)
    pred=torch.stack(baseline)
    assert torch.equal(pred[0,:,0],pred[0,:,1])
    assert torch.isfinite(torch.stack(margins)).all()
    # Predict before the next event, then feed its actual city.
    stream=natural(seed)[0]
    data=torch.as_tensor(stream,device='cuda')
    r=None;nat=[]
    for j in range(S):
        logits=advance(p,expand(data[:,j,:3]),w,r,read=True)
        nat.append(logits.argmax(-1))
        r=advance(p,expand(data[:,j,:4]),w,r)
    assert digest(p,w)==before
    to_np=lambda a:a.cpu().numpy().astype('int16')
    np.savez_compressed(out/f'pred_{seed}_{age}.npz',seed=seed,age=age,model=before,source=sha(ck),
                  pred=to_np(pred),margin=torch.stack(margins).cpu().numpy(),target=to_np(y),
                  probes=to_np(torch.stack(alts)) if alts else np.empty(0),weights=w.cpu().numpy(),
                  natural=to_np(torch.stack(nat,dim=-1)))
    print('scored',seed,age,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),int(sys.argv[2]))
    else:
        folder=Path('runs')
        pending={(s,a) for s in SEEDS for a in AGES}
        while pending:
            any_done=False
            for s,a in sorted(pending):
                if (folder/f'pred_{s}_{a}.npz').exists():
                    pending.remove((s,a));continue
                net=folder/f'net_{s}_{a}.npz'
                if not net.exists() or time.time()-net.stat().st_mtime<2:continue
                evaluate(s,a)
                pending.remove((s,a))
                any_done=True
            if not any_done and pending:time.sleep(8)
        print('evaluation complete')
