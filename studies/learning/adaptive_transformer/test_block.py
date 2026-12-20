"""CPU regression checks. Run from repository root with Python and PyTorch."""
from copy import deepcopy
import torch
from block import AdaptiveTransformerBlock, UpdateController, Projection, partners, contrast
from benchmark import ROOT, convert, m, ce, optimizer, pack, np, sys


def equal_state(a, b):
    z, w = a.state_dict(), b.state_dict()
    assert z.keys() == w.keys()
    assert all(torch.equal(z[k], w[k]) for k in z)


def check():
    torch.set_num_threads(2)
    torch.manual_seed(6399)
    plain = m.Model().eval()
    changed = convert(deepcopy(plain))
    count = sum(p.numel() for p in changed.parameters())
    assert count == sum(p.numel() for p in plain.parameters())
    equal_state(plain, changed)
    data = pack('train', np.random.default_rng(91093), 16*34)
    batches = list(zip(*(z.split(16) for z in data)))
    x, y, t = batches[0]
    for model in (plain, changed):
        ce(model(x, y), t).backward()
    assert torch.equal(plain(x, y), changed(x, y))
    assert all(torch.equal(a.grad, b.grad) for a, b in zip(plain.parameters(), changed.parameters()))
    print('PASS encoder/decoder logits and gradients, parameters', count)

    def update(model, opt, batch, ctrl=None):
        opt.zero_grad(set_to_none=True)
        a, b, c = batch
        ce(model(a, b), c).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if ctrl is None:
            opt.step()
        else:
            ctrl.step(opt)

    ctrl = UpdateController(changed)
    opts = optimizer(plain), optimizer(changed)
    for i, batch in enumerate(batches[:19]):
        update(changed, opts[1], batch, ctrl)
        if i < 16:
            update(plain, opts[0], batch)
            equal_state(plain, changed)
    print('PASS no adaptive edits through step 16')
    saved = deepcopy((changed.state_dict(), opts[1].state_dict(), ctrl.state_dict()))
    restored = convert(m.Model().eval())
    copy_opt = optimizer(restored)
    copy_ctrl = UpdateController(restored)
    for item, sd in zip([restored, copy_opt, copy_ctrl], saved):
        item.load_state_dict(sd)
    for batch in batches[19:]:
        update(changed, opts[1], batch, ctrl)
        update(restored, copy_opt, batch, copy_ctrl)
        equal_state(changed, restored)
        equal_state(ctrl, copy_ctrl)
    plain.load_state_dict(changed.state_dict(), strict=True)
    assert torch.equal(plain(x, y), changed(x, y))
    print('PASS step 19 checkpoint continued identically through 34, plain inference identical')
    print('Controller bytes', sum(z.numel()*z.element_size() for z in ctrl.buffers()))

    # Compare against the previous experiment's implementation on real updates.
    sys.path.insert(0, str(ROOT.parent / 'plasticity'))
    import train as old
    torch.manual_seed(6401)
    plain = m.Model().eval()
    changed = convert(deepcopy(plain))
    ctrl = UpdateController(changed, mode='always')
    opt, new_opt = optimizer(plain), optimizer(changed)
    banks = [old.Channels(items, 'dynamic', 1) for items in old.params(plain).values()]
    original_share = old.share
    old.share = lambda u, e: original_share(u, e, -.6)
    try:
        for j, batch in enumerate(batches, 1):
            a, b, c = batch
            opt.zero_grad(set_to_none=True)
            ce(plain(a,b), c).backward()
            torch.nn.utils.clip_grad_norm_(plain.parameters(), 1.)
            with torch.no_grad():
                for bank in banks:
                    bank.watch()
                opt.step()
                for bank in banks:
                    bank.fold()
                    if j % 8 == 0:
                        bank.refresh(6401, True)
            update(changed, new_opt, batch, ctrl)
            equal_state(plain, changed)
    finally:
        old.share = original_share
    print('PASS always mode reproduces original difference updates over 34 steps')

    a = torch.tensor([[[1.,0.],[1.,0.],[-1.,0.]]])
    edge = partners(a @ a.mT, .2)
    assert edge.tolist() == [[1,0,2]]
    a[:,1] = torch.tensor([0.,1.])
    assert partners(a @ a.mT, .2).tolist() == [[0,1,2]]
    u = torch.randn(4,3,15)
    u[0].zero_()
    v = contrast(u, edge.expand(4,-1), .6)
    torch.testing.assert_close(u.norm(dim=(1,2)), v.norm(dim=(1,2)))
    block = AdaptiveTransformerBlock(24, 3, 64, dropout=0)
    opt = torch.optim.AdamW(block.parameters())
    ctrl = UpdateController(block, window=2)
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        block(torch.randn(2,5,24)).square().mean().backward()
        ctrl.step(opt)
    print('PASS partner breakup, norm matching, zero and non-default dimensions')

    # Identical first three steps, then opposite feedback from batch four.
    # The gate may change only after committing the fourth AdamW update.
    for sign in (1, -1):
        layer = Projection(2, 2)
        base = deepcopy(layer)
        opt = torch.optim.AdamW(layer.parameters())
        ref = torch.optim.AdamW(base.parameters())
        ctrl = UpdateController(layer, window=2)
        bank = ctrl.banks[0]
        for step in range(4):
            g = torch.tensor([[1., .8], [1., -.4]])
            if step == 3:
                assert not bank.enabled.any() and bank.previous.norm() > 0
                g = sign * bank.previous[0].clone()
            layer.weight.grad = g.clone()
            base.weight.grad = g.clone()
            ctrl.step(opt)
            ref.step()
            equal_state(layer, base)
        assert bool(bank.enabled[0]) == (sign > 0)
    print('PASS opposite feedback switches the next gate without editing the current step')


if __name__ == '__main__':
    check()

