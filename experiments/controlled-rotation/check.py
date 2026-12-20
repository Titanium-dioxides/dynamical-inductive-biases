from model import *
from dynamic import online
from phase import rotate,sparse,K
import tempfile
def check():
    torch.manual_seed(95001)
    n=16;b=4
    v=torch.randn(M,b,n,2*K,device='cuda')
    old=torch.randn(M,b,2*K,device='cuda')
    theta=torch.randn(M,b,n,T,2,device='cuda')*.3
    k=kernel(n,'cuda')
    read,end=sparse(v,old,theta,k[:2],'native',k[2],None)
    for i in range(M):
        for j in range(K):
            rel=(i==3 or (i==5 and j>=3))
            f=(j%3+1 if i==5 else j+1)
            phi=theta[i,:,:,:,int(i==5 and j>=3)]*f
            if i==0:phi=phi*0
            if i==1:phi=phi*0+np.pi*f/8
            z=old[i,:,2*j:2*j+2]
            for pos in range(n):
                ang=phi[:,pos]
                expect=rotate(z[:,None,:],ang) if i!=4 else z[:,None,:]*ang.cos().unsqueeze(-1)
                assert torch.allclose(expect,read[i,:,pos,:,2*j:2*j+2],atol=3e-5)
                q=v[i,:,pos,2*j:2*j+2]
                if rel:z=.94*z+.06*rotate(q,-ang[:,2])
                elif i==4:z=.94*z+.06*q*ang[:,2].cos()[:,None]
                else:z=.94*expect[:,2]+.06*q
            assert torch.allclose(z,end[i,:,2*j:2*j+2],atol=3e-5)
    print('PASS direct recurrence for all frequencies and arms')
    p=[nn.Parameter(v.detach().repeat(M,1,1)) for v in init(96001,'cuda')]
    p.append(nn.Parameter(.01*torch.randn(M,D+1,2,device='cuda')))
    x,mask=stream(96001,0,64)
    x=torch.as_tensor(x[2,:b,:,:4],device='cuda',dtype=torch.long)
    w=torch.zeros(M,L,3,device='cuda').softmax(-1)
    mem=torch.randn(L,M,b,3,H,device='cuda',requires_grad=True)*.1
    mem=mem.detach().requires_grad_()
    flag=torch.ones(M,b,device='cuda',dtype=torch.bool)
    flag[:,1]=False
    logits,z=chunk(p,x,w,mem,flag,k)
    with torch.no_grad():
        # Future sentences and the target location cannot influence its own logit.
        changed=x.clone()
        changed[:,9:]=7
        changed[:,8,3]=5
        y,_=chunk(p,changed,w,mem,flag,k)
        assert torch.equal(y[:,:,:8],logits[:,:,:8])
        assert torch.equal(y[:,:,8,:3],logits[:,:,8,:3])
        other=x.clone();other[:,:,2:]=9
        y,_=chunk(p,other,w,mem,flag,k)
        assert torch.equal(y[:,:,0,:2],logits[:,:,0,:2])
        y,_=chunk(p,x,w,mem*0,flag,k)
        assert torch.equal(y[:,1],logits[:,1])
        assert not torch.equal(y[:,0],logits[:,0])
        carry=mem
        rows=[]
        for j in range(n):
            a,carry=chunk(p,x[:,j:j+1],w,carry,flag if j==0 else torch.ones_like(flag),kernel(1,'cuda'))
            rows.append(a)
        err=(logits-torch.cat(rows,2)).abs().max().item()
        print('streaming error',err)
        assert err<.001 and torch.allclose(z,carry,atol=.001)
        # All operators disabled should reproduce plain online transformer history.
        y,state=chunk(p,x,w,mem,flag,k,mode='off')
        saved=mem*flag[None,:,:,None,None]
        plain=[]
        for j in range(n):
            saved,r=online(p,x[None,:,j].expand(M,-1,-1),w,saved)
            plain.append(r)
        assert torch.allclose(y,torch.stack(plain,2),atol=.001)
        assert torch.allclose(y[0],logits[0],atol=.001)
    logits[:,:,:,2].square().mean().backward()
    assert mem.grad is None and not z.requires_grad
    gr=p[-1].grad.abs().sum(1)
    print('controller grads',gr)
    assert (gr[:2]==0).all() and (gr[2:,0]>0).all() and gr[-1,1]>0 and (gr[:-1,1]==0).all()
    assert all(v.grad.isfinite().all() for v in p)
    print('PASS no answer/future leak, ordinary equivalence, reset, detach and controller gradients')
if __name__=='__main__':check()

