"""Parity against original source and small-block numerical checks."""
import sys
import torch
from bench import ROOT, Net, synth, np, ce
from rule import FrozenUpdate, encoder_response, strength, tile_graph, redirect, dense_graph
sys.path.insert(0,str(ROOT.parent/'learned_relations'))
from controller import kernels,relation,move


def check():
    torch.set_num_threads(1)
    torch.manual_seed(86117)
    coeff=encoder_response()
    alpha=strength(coeff)
    print('Donor scalar',alpha)
    for n,c in [(8,48),(4,96)]:
        g=torch.randn(n,c,48)
        g=torch.nn.functional.normalize(g,dim=-1)
        gram=g@g.mT
        state=torch.load(ROOT.parent/'learned_relations'/'policy.pt',weights_only=True,map_location='cpu')
        k=0 if n==8 else 1
        source=relation(kernels(gram),state[f'banks.{k}.matrix'][:n],state[f'banks.{k}.offsets'][:n])
        r=dense_graph(gram,coeff[k])
        torch.testing.assert_close(r,source,rtol=0.,atol=0.)
        u=torch.randn_like(g)
        torch.testing.assert_close(move(u,r),redirect(u,r),rtol=1.e-5,atol=2.e-6)
    print('PASS original kernel and channel mapping')
    for d in (48,96):
        for mode in ('transfer','tile'):
            torch.manual_seed(d)
            net=Net('sort',d)
            ctrl=FrozenUpdate(net.blocks,mode,coeff)
            opt=torch.optim.AdamW(net.parameters(),lr=.0025,betas=(.9,.98),weight_decay=.01,foreach=True)
            rng=np.random.default_rng(512)
            for t in range(18):
                x,y=synth('sort',32,rng)
                opt.zero_grad(set_to_none=True)
                ce(net(x),y).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                # Reconstruct the unmodified AdamW step from the identical starting state.
                from copy import deepcopy
                other=deepcopy(net)
                ref=torch.optim.AdamW(other.parameters(),foreach=True)
                ref.load_state_dict(deepcopy(opt.state_dict()))
                for p,q in zip(net.parameters(),other.parameters()):q.grad=p.grad.clone()
                old=[p.detach().clone()*(1.-.0025*.01) for p in net.parameters()]
                ctrl.step(opt)
                ref.step()
                for start,p,q in zip(old,net.parameters(),other.parameters()):
                    if t<9:assert torch.equal(p,q)
                    torch.testing.assert_close((start-p).norm(),(start-q).norm(),rtol=2.e-5,atol=2.e-7)
            for r in ctrl.graph:
                assert r.diagonal(dim1=-1,dim2=-2).count_nonzero()==0
                assert (r-r.mT).abs().max()<1.e-6
                assert torch.linalg.eigvalsh(r).abs().max()<=.90001
            print('PASS',mode,d,'step norms, symmetry, spectrum; bytes',ctrl.extra_bytes())
    z=torch.zeros(2,32,16)
    assert torch.equal(redirect(z,tile_graph(z,alpha)),z)
    print('PASS zero gradients')


if __name__=='__main__':
    check()
