"""Check local path semantics and ensure that arms start with the same parameters."""
from student import *
tests={}
for arm in ARMS:
    torch.manual_seed(123)
    net=LexicalPath(arm).eval()
    net.alpha=float(curve()[-1])
    mem=torch.randn(3,5,48,requires_grad=True)
    lex=torch.randn(3,5,48,requires_grad=True)
    net.lex=lex
    y=net.dec[1].mem.v(mem)
    direction=torch.randn_like(y)
    a,b=torch.autograd.grad((y*direction).sum(),(mem,lex),allow_unused=True)
    tests[arm]=(y.detach(),a,torch.zeros_like(lex) if b is None else b)
    print(arm,sum(p.numel() for p in net.parameters()),float(a.norm()),float(tests[arm][2].norm()))
for i in range(3):
    for arm,control in [('schedule','constant'),('forward','schedule' if i==0 else 'original'),('backward','original' if i==0 else 'schedule')]:
        torch.testing.assert_close(tests[arm][i],tests[control][i],atol=2e-6,rtol=1e-5)
assert not torch.allclose(tests['original'][0],tests['schedule'][0])
print('PASS')
