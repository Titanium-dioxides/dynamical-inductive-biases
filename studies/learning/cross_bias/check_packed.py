"""Packing equivalence, step norms, resume, export and scalar provenance."""
from copy import deepcopy
from bench import Net, np, synth, ce
from rule import strength, encoder_response
from packed import LocalStep,pack_blocks,unpack_state,DONOR_ALPHA
from layer import CompactEncoderLayer
import torch


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=.0025,betas=(.9,.98),foreach=True)


def update(net,opt,ctrl,batch):
    x,y=batch
    opt.zero_grad(set_to_none=True)
    ce(net(x),y).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    ctrl.step(opt)


def check():
    torch.set_num_threads(1)
    assert abs(strength(encoder_response())-DONOR_ALPHA)<1.e-7
    rng=np.random.default_rng(4210)
    torch.manual_seed(6421)
    for d in (48,96):
        a=Net('sort',d)
        b=deepcopy(a)
        pack_blocks(b.blocks)
        assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
        x,y=synth('sort',32,rng)
        torch.testing.assert_close(a(x),b(x),rtol=1.e-5,atol=1.e-6)
        for model in [a,b]:
            ce(model(x),y).backward()
        torch.testing.assert_close(torch.cat([q.weight.grad for q in
            [a.blocks[0].selfatt.q,a.blocks[0].selfatt.k,a.blocks[0].selfatt.v]]),
            b.blocks[0].selfatt.qkv.weight.grad,rtol=1.e-4,atol=2.e-7)
        ctrl=LocalStep(b.blocks)
        opt=optimizer(b)
        for t in range(13):
            update(b,opt,ctrl,synth('sort',32,rng))
        restored=deepcopy(b)
        ref=LocalStep(restored.blocks)
        other=optimizer(restored)
        other.load_state_dict(deepcopy(opt.state_dict()))
        ref.load_state_dict(deepcopy(ctrl.state_dict()))
        for t in range(8):
            batch=synth('sort',32,rng)
            before=ctrl.stack().detach()*(1-.0025*.01)
            update(b,opt,ctrl,batch)
            update(restored,other,ref,batch)
            assert torch.equal(ctrl.stack(),ref.stack())
            if t==0:
                # Check the actual unedited AdamW proposal from the current moments.
                for (p,tr),val in zip(ctrl.ws, (before-ctrl.stack()).view(-1,d).split(ctrl.sizes)):
                    st=opt.state[p]
                    u=.0025*st['exp_avg']/(1-.9**14)/((st['exp_avg_sq']/(1-.98**14)).sqrt()+1.e-8)
                    torch.testing.assert_close(u.norm(),val.norm(),rtol=1.e-5,atol=1.e-7)
        a.load_state_dict(unpack_state(b))
        torch.testing.assert_close(a(x),b(x),rtol=1.e-5,atol=1.e-6)
        small=CompactEncoderLayer(d)
        small.load_state_dict(b.blocks[0].state_dict())
        h=torch.randn(3,8,d)
        assert torch.equal(small(h),b.blocks[0](h))
        print('PASS packed forward/backward, actual update norms, restore, split export',d)


if __name__=='__main__':
    check()
