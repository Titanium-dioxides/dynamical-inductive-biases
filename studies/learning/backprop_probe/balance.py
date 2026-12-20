"""Same-function interventions on each attention head. No pretrained weights required."""
from survey import *
def spow(x,p):
    eig,u=torch.linalg.eigh((x+x.mT)*.5)
    assert eig.min()>0
    return (u*eig.pow(p).unsqueeze(-2))@u.mT
def normalizer(a,b):
    x=a@a.mT
    y=b@b.mT
    h=spow(x,0.5)
    hi=spow(x,-0.5)
    return spow(hi@spow(h@y@h,0.5)@hi,0.5)

@torch.no_grad()
def change(net,power=1.,mode='both'):
    # Solve H X H = Y where H=S^2. Apply S to rows A and S^(-T) to B.
    # Q,K have biases. V includes bias, O has only the input columns transformed.
    maxerr=0.
    for block in BLOCKS:
        att=net.get_submodule(block)
        for kind in ('vo','qk'):
            if mode not in ('both',kind):continue
            def read(layer,bias):
                z=layer.weight if bias else layer.weight.T
                if bias:z=torch.cat((z,layer.bias[:,None]),1)
                return z.double().reshape(m.H,-1,z.size(1))
            def write(layer,bias,t):
                z=t.flatten(0,1)
                if bias:
                    layer.weight.copy_(z[:,:-1])
                    layer.bias.copy_(z[:,-1])
                else:layer.weight.copy_(z.T)
            va=kind=='vo'
            left,right=(att.v,att.o) if va else (att.q,att.k)
            a,b=read(left,True),read(right,not va)
            s=spow(normalizer(a,b),power)
            aa=s@a
            bb=torch.linalg.solve(s.mT,b)
            maxerr=max(maxerr,(aa.mT@bb-a.mT@b).abs().max().item())
            if power==1:assert (aa@aa.mT-bb@bb.mT).abs().max()<1e-8
            write(left,True,aa)
            write(right,not va,bb)
    assert maxerr<1e-9
    return maxerr
