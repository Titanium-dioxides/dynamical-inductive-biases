from model import *
from schedule import streams
torch.set_num_threads(2)
p=initall('cpu')
x=torch.tensor(np.stack([streams(seed,1)[0,1] for seed in SEEDS]),dtype=torch.long).repeat_interleave(3,0)
w=torch.linspace(-1,1,M*L*3).reshape(M,L,3).softmax(-1)
def test(angle):
    train=train_forward(p,x[:,:,:,:4],w,kernel('cpu',angle))[0]
    state=None;errs=[]
    for i in range(S):
        y=advance(p,x[:,:,i,:3],w,state,read=True)
        errs.append(float((y-train[:,:,i,2]).abs().max().detach()))
        state=advance(p,x[:,:,i,:4],w,state,theta=angle)
    assert max(errs)<1.e-4
    assert not state[:,::3].any()
    print("online max error",D,angle,max(errs))
    train.square().mean().backward()
    assert all(torch.isfinite(k.grad).all() for k in p)
test(ANGLE)
test(0)
w=torch.ones_like(w)/3
ref=train_forward(p,x[:,:,:,:4],w,kernel('cpu',0))[0]
assert torch.equal(ref[1::3],ref[2::3])
other=x.clone();other[:,:,48:,3]=(other[:,:,48:,3]-23+1)%16+23
a=train_forward(p,x[:,:,:,:4],w,kernel('cpu'))[0]
b=train_forward(p,other[:,:,:,:4],w,kernel('cpu'))[0]
assert torch.equal(a[:,:,:48],b[:,:,:48]) and torch.equal(a[:,:,48,:3],b[:,:,48,:3])
print("zero angle, no history, future exclusion OK")
