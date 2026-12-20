from train import train
from model import *
from endpoint import check
import sys,tempfile
def validate():
    check()
    torch.manual_seed(144)
    x,masks=stream(95001,0,64)
    p=init(95001,'cuda')
    x=torch.as_tensor(x[1,:,:,:4],device='cuda',dtype=torch.long)
    b=len(x)
    old=torch.randn((L,1,b,3,H),device='cuda',requires_grad=True)
    flag=torch.arange(b,device='cuda')[None]%2==1
    a=torch.randn((1,L,3),device='cuda',requires_grad=True)
    w=a.softmax(-1)
    y,st=chunk(p,x,w,old,flag,kernel(W,'cuda'))
    assert not st.requires_grad
    ref=old.detach()*flag[None,:,:,None,None]
    outputs=[]
    for j in range(W):
        ref,out=online(p,x[None,:,j],w,ref)
        outputs.append(out)
    assert torch.allclose(st,ref,atol=1e-4,rtol=1e-4)
    assert torch.allclose(y,torch.stack(outputs,2),atol=1e-4,rtol=1e-4)
    with torch.no_grad():
        z=x.clone();z[:,8:]=1
        later,_=chunk(p,z,w,old,flag,kernel(W,'cuda'))
        assert torch.equal(y[:,:,:8],later[:,:,:8])
        fresh,_=chunk(p,x,w,old*0,flag,kernel(W,'cuda'))
        assert torch.equal(y[:,::2],fresh[:,::2])
        assert not torch.equal(y[:,1::2],fresh[:,1::2])
    y.square().mean().backward()
    assert old.grad is None and a.grad.abs().sum()>0 and p[1].grad.abs().sum()>0
    # Repeated identical covariance sketches simulate already stable features.
    # The gradient comes from the preceding language-model forward/backward pass.
    u=torch.zeros(M,L,3,device='cuda')
    prev=torch.zeros(M,L,H*8,device='cuda')
    ok=torch.zeros(M,L,dtype=torch.long,device='cuda')
    ema=torch.zeros_like(u)
    sketch=torch.randn_like(prev)
    for j in range(1,6):
        _,enabled=advance(u,prev,ok,ema,sketch.clone(),a.grad.repeat(M,1,1)*WINDOW,j*WINDOW,WINDOW,0)
        if j<5:assert not enabled.any() and not u.any()
    assert enabled[:-1].all() and not enabled[-1].any()
    assert u[:-1].abs().sum()>0 and not u[-1].any()
    assert not torch.equal(mix(u)[1],mix(u)[4])
    print('PASS stable-gate positive control and fixed negative control')
    print('PASS causal, state, masking, gradients, order',flush=True)
if __name__=='__main__':
    validate()
    root=Path(tempfile.mkdtemp(prefix='check_',dir='.'))
    train(95001,root/'full',True)
    train(95001,root/'split',True,96)
    train(95001,root/'split',True)
    def read(tag):
        return torch.load(root/tag/'95001'/'resume.pt',map_location='cpu',weights_only=True)
    x,y=read('full'),read('split')
    for key in ['state','a','ok','prev','ema']:
        assert torch.equal(x[key],y[key]),key
    for u,v in zip(x['p'],y['p']):assert torch.equal(u,v)
    assert x['history']==y['history']
    assert not x['a'][-1].any() and x['ema'][:-1].abs().sum()>0
    if not x['a'][1].any():
        assert all(torch.equal(u[1],u[4]) for u in x['p'])
    else:
        assert any(not torch.equal(u[1],u[4]) for u in x['p'])
    print('PASS resumed matches uninterrupted incl. all params. Active counts',x['ok'].tolist(),flush=True)
