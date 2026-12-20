"""One-bit intervention. Keep all following events identical for up to 1,023 steps."""
from bank import *
from pathlib import Path
import time
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
root=Path('runs')/f'rep{PART}'
device='cuda'
@torch.no_grad()
def test():
    path=root/'orbit_net.npz'
    while not (root/'orbit_eval.npz').exists():time.sleep(5)
    with np.load(path) as z:p=[torch.tensor(z[f'w{k}'],device=device) for k in range(15)]
    w=torch.ones(M,L,3,device=device)/3
    n=192
    # Independent fair suffix. No probabilities inherited from the training scenes.
    b=np.stack([np.random.default_rng(s+717172).integers(2,size=(n,1024)) for s in SEEDS])
    b[:,:,0]=0
    both=np.stack([b,b.copy()],axis=1)
    both[:,1,:,0]=1
    x=torch.tensor(both.reshape(len(SEEDS),2*n,1024),device=device).repeat_interleave(3,0)
    sizes=[16,32,48,64,96,160,256,512,1024]
    # All checkpoints in this list occur at phase zero. Only score the counter.
    seq=torch.tensor([0,1,17,23],device=device).expand(M,2*n,-1).clone()
    state=None; truths=[];pred=[];dist=[]
    for t in range(1,1025):
        seq[:,:,3]=23+x[:,:,t-1]
        state=advance(p,seq,w,state)
        if t in sizes:
            z=advance(p,seq[:,:,:3],w,state,read=True)
            y=(x[:,:,:t].sum(-1)%16).reshape(M,2,n)
            v=z[:,:,16:32].argmax(-1).reshape(M,2,n)
            assert torch.equal((y[:,0]+1)%16,y[:,1])
            pred.append(v);truths.append(y)
            dist.append((state[:,:,:n]-state[:,:,n:]).square().mean((0,2,3,4)).sqrt())
    np.savez_compressed(root/'flip.npz',steps=sizes,pred=torch.stack(pred).cpu().numpy().astype(np.int8),
                        target=torch.stack(truths).cpu().numpy().astype(np.int8),rms=torch.stack(dist).cpu().numpy())
    print('complete',PART,flush=True)
if __name__=='__main__':test()
