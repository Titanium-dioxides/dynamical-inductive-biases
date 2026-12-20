from route import *
from transplant import StageRouting
torch.set_num_threads(1)
def check():
    torch.manual_seed(3996)
    m=Routed('recall','attenuate')
    x=data('recall',31111,1)[0,:4,:-1].cpu()
    weights=list(m.parameters())
    baseline=m(x).detach()
    errors=[]
    for mode,tag in [('extracted','attenuate'),('fixed','static'),('uniform',None),('backwards','reverse'),('amplify','dynamic'),('peak_scalar',None),('constant','static'),('disabled','base')]:
        route=StageRouting(mode=mode)
        sched=routing('recall',tag or 'dynamic',1024)
        for t in sorted(sched):
            route.set_step(t,1024)
            expected=sched[t].cpu()
            if mode in ('backwards','fixed'):expected=-expected
            if mode in ('uniform','constant','peak_scalar'):
                if mode=='peak_scalar':expected=sched[48].cpu()
                ix=torch.arange(8)//2
                expected=-expected[ix[:,None]>ix[None,:]].mean().expand_as(expected)
            m.strength.copy_(expected)
            ref=m(x)
            g=torch.autograd.grad(ref.square().mean(),weights)
            h=m.embed(x)
            h=route(m.blocks,h,m.mask[:h.size(1),:h.size(1)])
            z=F.linear(m.final(h[:,-1]),m.token.weight)[:,64:]
            assert torch.equal(z,baseline) and torch.equal(z,ref)
            v=torch.autograd.grad(z.square().mean(),weights)
            errors.append(max(float((a-b).abs().max()) for a,b in zip(v,g)))
    assert max(errors)<1.e-6
    assert len(list(route.parameters()))==0
    print('validated stages and modes:',len(errors),'max gradient error',max(errors))
if __name__=='__main__':check()
