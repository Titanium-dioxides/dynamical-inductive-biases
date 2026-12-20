from dynamic import *
from pathlib import Path
from schedule import streams
p=[a.repeat(len(ARMS),1,1).detach().requires_grad_() for a in init(94002,'cuda')]
x=torch.tensor(streams(94002,1)[0,1,:,:,:4],device='cuda',dtype=torch.long)
x=x[None].repeat(len(ARMS),1,1,1)
k=operators('cuda')
perm=shuffle(k[-1],B)
assert torch.equal(perm.sort(-1).values,torch.arange(S,device='cuda').expand_as(perm))
assert torch.equal(perm>=torch.arange(S,device='cuda')[:,None],(k[2]<0)[None].expand_as(perm))
a=torch.randn(L,3,device='cuda',requires_grad=True)
w=mix(a,ARMS,1.)
assert torch.equal(w[3],w[0].flip(0)) and torch.equal(w[0],w[4])
args=(p,x,w,k,1.,True)
pred=forward(*args,perm=perm)[0]
assert torch.equal(pred,forward(*args,perm=perm,cut=True)[0])
assert not torch.autograd.grad(pred[1:].square().mean(),a,retain_graph=True)[0].any()
pred.square().mean().backward()
assert all(torch.isfinite(v.grad).all() for v in p) and a.grad.abs().sum()>0
with torch.no_grad():
    z=None;out=[]
    for t in range(S):
        z,r=online(p,x[:,:,t],w,z,sparse=6)
        out.append(r)
    err=(pred-torch.stack(out,2)).abs().flatten(1).amax(1)
    print('native vs online (P placebo uses shuffled history in training only)',err.tolist())
    assert err[[0,1,2,3,5,6]].max()<2.e-4
    assert (pred[1]-pred[6]).abs().max()>1e-6
    assert err[4]>1.e-4
    x[:,:,51:,3]=23
    other=forward(*args,perm=perm)[0]
    assert torch.equal(other[:,:,:51],pred[:,:,:51])
    assert torch.equal(other[:,:,51,:3],pred[:,:,51,:3])
    z=mix(a,ARMS,0.)
    same=forward(p,x,z,k,0.,True,perm=perm)[0]
    assert torch.equal(same,forward(p,x,z,k,0.,False)[0])
    assert torch.equal(same,same[:1].expand_as(same))
    print('passed reset equality, strict prefix, no gradients from controls and no future leaks')
