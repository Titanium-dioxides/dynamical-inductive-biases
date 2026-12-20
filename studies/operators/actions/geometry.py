"""Exact prefix formula for six 2-D pairs. No event index or key labels supplied to the controller."""
import math, torch
ARMS=['ema','rotation','shear','reflection','mixed','harmonic','upper','relative']
M=len(ARMS)
K=6
RHO=.94
def rotate(x,phi):
    c,s=phi.cos(),phi.sin()
    u,v=x.unbind(-1)
    return torch.stack((u*c-v*s,u*s+v*c),-1)
def transform(x,t,theta,off=False):
    # Transform from the common frame to the event frame. t,theta negated for inverse.
    if off:return x
    freq=x.new_tensor([1.,2.,3.,4.,5.,6.]) if not hasattr(transform,'freq') else transform.freq
    a,b=x.unbind(-1)
    def shear(i):return torch.stack([a[i]+b[i]*t/16,b[i]],-1)
    def reflect(i):return torch.where((t.abs()%2==1).unsqueeze(-1),x[i].flip(-1),x[i])
    angle=t*(math.pi/8)
    mixed=torch.cat((rotate(x[4,...,:2,:],angle),shear(4)[...,2:4,:],reflect(4)[...,4:,:]),-2)
    return torch.stack([x[0],rotate(x[1],angle),shear(2),reflect(3),mixed,rotate(x[5],angle*freq),
                        rotate(x[6],theta[6]*freq),rotate(x[7],theta[7]*freq)])
def history(writes,angle,off=False):
    # writes [arm,batch,time,12]. Last write may be zero for a read-only query.
    m,b,n,_=writes.shape
    t=torch.arange(1,n+1,device=writes.device,dtype=writes.dtype)[None,:,None]
    theta=torch.cat([angle[:6],angle[6:7].cumsum(2),angle[7:]],0).unsqueeze(-1)
    local=transform(writes.view(m,b,n,K,2),-t,-theta,off)
    decay=(RHO**t).unsqueeze(-1)
    z=(local/decay).cumsum(2)*decay*(1-RHO)
    return transform(z,t,theta,off).flatten(-2)

def check():
    torch.manual_seed(244)
    x=torch.randn(M,7,31,K*2,dtype=torch.float64)
    a=torch.randn(M,7,31,dtype=torch.float64)
    y=history(x,a)
    state=torch.zeros_like(x[:,:,0]).reshape(M,7,K,2)
    for j in range(31):
        before=a[:,:,j-1] if j else 0.
        inc=a[:,:,j].clone()
        inc[7]=inc[7]-(before[7] if j else 0.)
        state=RHO*transform(state,x.new_ones((1,1)),inc.unsqueeze(-1))+(1-RHO)*x[:,:,j].view(M,7,K,2)
        assert torch.allclose(state.flatten(-2),y[:,:,j],atol=1e-10)
    x[:,:,19:]+=1
    a[:,:,19:]+=1
    assert torch.equal(y[:,:,:19],history(x,a)[:,:,:19])
    assert torch.allclose(history(x,a,True)[0],history(x,a)[0])
    print('PASS causal prefix and stepwise recurrence for all 8 arms')
