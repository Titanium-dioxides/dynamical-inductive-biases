"""No test cases. Compare layerwise parallel history convolution to direct recurrence."""
from dynamic import *
from pathlib import Path

def check(path='smoke/0',age=160):
    f=torch.load(Path(path)/f'net_{age}.pt',map_location='cuda',weights_only=True)
    # All operations for one training seed.
    p=[v[:7].requires_grad_() for v in f['params']]
    w=f['w'][:7]
    x=torch.as_tensor(np.load('data/94101.npy',mmap_mode='r')[10:11,:2].copy(),device='cuda',dtype=torch.long).expand(C,-1,-1,-1).contiguous()
    args=(p,x[:,:,:,:4],w,operators('cuda'),1.,True)
    a,_,_=forward(*args)
    b,_,_=forward(*args,cut=True)
    assert torch.equal(a,b)
    a.square().mean().backward()
    assert all(torch.isfinite(v.grad).all() for v in p)
    with torch.no_grad():
        z=None;out=[]
        for t in range(96):
            z,r=online(p,x[:,:,t,:4],w,1.,z)
            out.append(r)
        err=(a-torch.stack(out,2)).abs().flatten(1).amax(1)
        print('online max errors',err.tolist())
        assert err.max()<3e-4
        x[:,:,70:,3]=24
        changed=forward(*args)[0]
        assert torch.equal(changed[:,:,:70],a[:,:,:70])
        assert torch.equal(changed[:,:,70,:3],a[:,:,70,:3])
        u=forward(p,x[:,:,:,:4],w,operators('cuda'),0.,True)[0]
        v=forward(p,x[:,:,:,:4],w,operators('cuda'),0.,False)[0]
        assert torch.equal(u,v)
        print('passed causality, finite gradients, matched gain at end of fade')
if __name__=='__main__':check()
