"""Unit and integration checks for the online relation optimizer."""
from copy import deepcopy
import torch
from controller import Bank, relation, move, kernels, LearnedRelations, norm
from run import convert, m, pack, optimizer, ce, np, ROOT
from block import Projection


def test_derivative():
    torch.manual_seed(501)
    # Actual next-batch nonlinear CE with fixed effective weights and previous proposal.
    bank = Bank([Projection(6, 5)]).double()
    u = torch.randn(1,5,6,dtype=torch.double)*.08
    anchor = torch.randn_like(u)
    x = torch.randn(11,6,dtype=torch.double)
    y = torch.arange(11)%5
    features = torch.randn(1,5,4,dtype=torch.double)
    a = torch.nn.functional.normalize(features,dim=-1)
    bank.basis.copy_(kernels(a@a.mT))
    bank.previous.copy_(u)
    with torch.no_grad():
        bank.matrix.normal_()
        bank.offsets.normal_()
    def loss(weight):
        return torch.nn.functional.cross_entropy(x @ weight[0].T,y)
    def value(matrix,offset):
        r=relation(bank.basis,matrix,offset)
        return loss(anchor-move(u,r))
    w = (anchor-move(u,bank.graph())).detach().requires_grad_()
    bank.feedback(torch.autograd.grad(loss(w),w)[0])
    errors = []
    for theta,grad,k in [(bank.matrix,bank.matrix.grad,0),(bank.offsets,bank.offsets.grad,1)]:
        for i in range(theta.numel()):
            d = torch.zeros_like(theta)
            d.view(-1)[i] = 1.e-5
            args = [bank.matrix.detach(),bank.offsets.detach()]
            def shifted(sign):
                p = args.copy()
                p[k] = p[k]+sign*d
                return value(*p).item()
            fd = (shifted(1)-shifted(-1))/2.e-5
            errors.append(abs(fd-grad.reshape(-1)[i].item()))
    print("Central difference max error",max(errors))
    assert max(errors)<1.e-8
    r=bank.graph().detach()
    assert torch.linalg.eigvalsh(r).abs().max()<=.900001
    assert r.min()<0 and r.max()>0
    torch.testing.assert_close(norm(u),norm(move(u,r)))
    assert move(torch.zeros_like(u),r).count_nonzero()==0
    # Changing channel labels consistently must not change the operation.
    ix=torch.randperm(5)
    rk=relation(kernels((a@a.mT)[:,ix][:,:,ix]),bank.matrix,bank.offsets[:,:,ix])
    torch.testing.assert_close(move(u[:,ix],rk),move(u,r)[:,ix])
    print("PASS symmetric signed graph, spectral bound, permutation and norm")


def equal(a,b):
    assert a.keys()==b.keys()
    for k in a:
        assert torch.equal(a[k],b[k]),k


def update(net,opt,ctrl,batch):
    x,ins,y=batch
    opt.zero_grad(set_to_none=True)
    ce(net(x,ins),y).backward()
    if ctrl:
        ctrl.step(opt)
    else:
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()


def test_model():
    torch.manual_seed(8510)
    plain=m.Model().eval()
    net=convert(deepcopy(plain))
    opt,ref=optimizer(net),optimizer(plain)
    ctrl=LearnedRelations(net)
    data=pack('train',np.random.default_rng(9536),16*25)
    batches=list(zip(*(v.split(16) for v in data)))
    print("Model and controller parameter counts",sum(p.numel() for p in net.parameters()),
          sum(p.numel() for p in ctrl.parameters()))
    for t,batch in enumerate(batches[:16],1):
        update(net,opt,ctrl,batch)
        if t<=9:
            update(plain,ref,None,batch)
            equal(net.state_dict(),plain.state_dict())
        if t==10:
            for bank in ctrl.banks:
                assert bank.offsets.abs().sum()>0 and bank.matrix.abs().sum()>0
    print("PASS no edits through step 9, online learning from step 10")
    state = deepcopy((net.state_dict(),opt.state_dict(),ctrl.training_state()))
    resumed=convert(m.Model().eval())
    opt2=optimizer(resumed)
    ctrl2=LearnedRelations(resumed)
    resumed.load_state_dict(state[0])
    opt2.load_state_dict(state[1])
    ctrl2.restore(state[2])
    for batch in batches[16:]:
        update(net,opt,ctrl,batch)
        update(resumed,opt2,ctrl2,batch)
        equal(net.state_dict(),resumed.state_dict())
        equal(ctrl.state_dict(),ctrl2.state_dict())
    plain.load_state_dict(net.state_dict(),strict=True)
    x,ins,_=batches[-1]
    assert torch.equal(net(x,ins),plain(x,ins))
    print("PASS resume across basis refreshes, standard inference bitwise identical")
    if (ROOT/'example.pt').exists():
        example = torch.load(ROOT/'example.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(example['weights'])
        opt.load_state_dict(example['adamw'])
        ctrl.restore(example['controller'])
        assert int(ctrl.completed)==192
        plain.load_state_dict(net.state_dict())
        assert torch.equal(net(x,ins),plain(x,ins))
        print('PASS example checkpoint')


if __name__=='__main__':
    torch.set_num_threads(2)
    test_derivative()
    test_model()
