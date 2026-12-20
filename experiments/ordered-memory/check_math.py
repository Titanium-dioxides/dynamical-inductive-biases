"""Run from the locked ordered experiment directory. CPU only, no checkpoint writes."""
import torch
from model import init, tokens, block, decode, mix, chunk, kernel, L, H, M, RATES

torch.set_num_threads(1)
torch.manual_seed(723)
B, S, T = 2, 16, 4
p = [v.detach().repeat(M, 1, 1) for v in init(723, "cpu")]
x = torch.randint(0, 40, (B, S, T))
z = 2 * torch.rand(L, M, B, 3, H) - 1
keep = torch.tensor([[True, False]] * M)
b = torch.randn(M, L, 3, requires_grad=True)
ref, end = chunk(p, x, mix(b), z, keep, kernel(S, "cpu"))
direction = torch.randn_like(ref)
ref_grad, = torch.autograd.grad((direction * ref).sum(), b)

h = tokens(p, x.reshape(1, B*S, T).expand(M, -1, -1))
ends, blends, reads = [], [], []
for l in range(L):
    h, a, v = block(p, l, h)
    a = a.reshape(M, B, S, T, H)
    c = (a[..., 0::2] - a[..., 1::2]).tanh()
    u = c.mean(-2)
    e = (c[..., :-1, :].roll(1, -1) * c[..., 1:, :]).mean(-2)
    q = torch.cat([u, e], -1)
    old = z[l] * keep[..., None, None]
    rho = a.new_tensor(RATES)[None, None, :, None]
    seq = []
    for t in range(S):
        seq.append(old)
        old = rho * old + (1 - rho) * q[:, :, t, None]
    ends.append(old)
    Z = torch.stack(seq, 2)
    r = (Z * mix(b)[:, None, None, l, :, None]).sum(-2)
    blends.append(Z)
    reads.append(r)
    U, E = r.chunk(2, -1)
    g = 0.175 * (U.unsqueeze(-2) + E.unsqueeze(-2) * c.roll(1, -1))
    assert g.abs().max().item() <= 0.350001
    a1 = torch.stack([a[..., 0::2] * (1+g), a[..., 1::2] * (1-g)], -1)
    h = h + torch.bmm(a1.reshape(M, B*S*T, H), v).reshape_as(h)
out = decode(p, h).reshape_as(ref)
grads = torch.autograd.grad((direction * out).sum(), [b] + reads)
manual = []
for l, (Z, r, delta) in enumerate(zip(blends, reads, grads[1:])):
    inner = ((Z - r.unsqueeze(-2)) * delta.unsqueeze(-2)).sum(-1)
    manual.append(mix(b)[:, l] * inner.sum((1, 2)))
manual = torch.stack(manual, 1)
manual[-1] = 0  # The fixed uniform control bypasses softmax.
for name, x1, x2, tol in [('logits', ref, out, 2e-5),
                          ('state', end, torch.stack(ends), 2e-5),
                          ('parallel vs sequential gradient', ref_grad, grads[0], 1e-3),
                          ('analytic vs autograd', manual, grads[0], 1e-4)]:
    print(name, 'max abs', (x1 - x2).detach().abs().max().item())
    torch.testing.assert_close(x1, x2, rtol=1e-4, atol=tol)
