"""Check the folded training rule against actual latent parameters and autograd."""
from train import *
from torch.func import functional_call

def explicit(P,S,edge,sign=1):
    i=torch.arange(edge.size(1)).expand_as(edge)
    scale=torch.where(edge==i,1.,(1-RHO)**.5).to(P.dtype).unsqueeze(-1)
    # Index shared state only once per unordered pair (minimum row ID).
    shared=S.gather(1,torch.minimum(i,edge).unsqueeze(-1).expand_as(S))
    signs=torch.where(i>edge,sign,1).to(P.dtype)
    return scale*P+((edge!=i)*signs).unsqueeze(-1)*RHO**.5*shared

def test():
    torch.set_num_threads(2)
    torch.manual_seed(119)
    net=m.Model().eval()
    stream=pack('train',np.random.default_rng(15857),16*9)
    batches=list(zip(*(t.split(16) for t in stream)))
    groups=[Channels(items,'dynamic',10) for items in params(net).values()]
    opt=torch.optim.AdamW(net.parameters(),lr=LR,betas=(.9,.98),weight_decay=DECAY,foreach=True)
    for i,(x,y,label) in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        h=net(x,y)
        ce(h,label).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        with torch.no_grad():
            for ch in groups:ch.watch()
            opt.step()
            if i<8:
                for ch in groups:ch.fold()
                if i==7:
                    for ch in groups:ch.refresh(119,True)
                continue
    # Reference is pre-update on step nine, after the first refresh.

    # Replay first eight steps to get the pre-proposal weights, including biases.
    torch.manual_seed(119)
    ref=m.Model().eval()
    r_opt=torch.optim.AdamW(ref.parameters(),lr=LR,betas=(.9,.98),weight_decay=DECAY,foreach=True)
    for a,b,c in batches[:8]:
        r_opt.zero_grad(set_to_none=True)
        ce(ref(a,b),c).backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(),1.)
        r_opt.step()
    r_opt.zero_grad(set_to_none=True)
    assert torch.equal(ref(x,y),h)
    effective={};latent=[]
    for group in groups:
        anchor=group.anchor
        ps=[torch.zeros_like(anchor,requires_grad=True) for j in range(2)]
        latent+=ps
        delta=explicit(*ps,group.edge)
        for d,(name,p,tr) in zip(delta.unbind(),group.items):
            base=ref.get_parameter(name)
            effective[name]=base+(d.T if tr else d)
    actual=functional_call(ref,effective,(x,y))
    assert torch.equal(h,actual)
    ce(actual,label).backward()
    print('Model logits agree exactly. True gradient and moment-preconditioned proposal checked separately.')
    for j,group in enumerate(groups):
        p,s=latent[2*j:2*j+2]
        edge=group.edge
        # Backpropagate the real loss through the explicit chart using the unclipped gradient.
        gg=torch.stack([ref.get_parameter(name).grad.T if tr else ref.get_parameter(name).grad for name,_,tr in group.items])
        out=explicit(p.grad,s.grad,edge)
        true=unscaled(gg,edge)
        torch.testing.assert_close(out,true,rtol=2e-5,atol=1e-7)
        proposal=group.anchor-group.stack()
        # A linear surrogate with effective gradient equal to the AdamW proposal.
        dp,ds=torch.autograd.grad((explicit(p,s,edge)*proposal).sum(),[p,s])
        step=explicit(dp,ds,edge)
        norm=lambda u:u.norm(dim=(1,2),keepdim=True)
        expected=step*(norm(proposal)/norm(step).clamp_min(1e-30))
        with torch.no_grad():group.fold()
        observed=group.anchor-group.stack()
        torch.testing.assert_close(expected,observed,atol=3e-8,rtol=2e-5)
        print('Matrices',len(group.items),'shared pairs',int((edge!=group.identity).sum())//2,
              'gradient max error',float((true-out).abs().max()),'step max error',float((expected-observed).abs().max()))
        dp,ds=torch.autograd.grad((explicit(p,s,edge,-1)*proposal).sum(),[p,s])
        contrast=explicit(dp,ds,edge,-1)
        raw=unscaled(proposal,edge,-RHO)
        torch.testing.assert_close(contrast,raw,rtol=2e-5,atol=3e-8)
        print('contrast maximum error',float((raw-contrast).abs().max()))
    # Sign test: persistent peers connect, opposite directions are not forced together.
    a=torch.tensor([[[1.,0],[1.,0],[-1.,0.]]])
    assert matching(a@a.mT).tolist()==[[1,0,2]]
    a[0,1]=torch.tensor([0.,1.])
    assert matching(a@a.mT).tolist()==[[0,1,2]]
    print('PASS')
if __name__=='__main__':test()



