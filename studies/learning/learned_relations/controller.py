"""A signed graph over projection channels, trained by online one-step hypergradients."""
import torch
from torch import nn
from torch.nn import functional as F


def kernels(cosine):
    """Four symmetric, nonnegative neighborhood kernels with zero diagonals."""
    x = cosine.clone()
    x.diagonal(dim1=-2, dim2=-1).zero_()
    halves = torch.stack([x.relu(), (-x).relu()], dim=1)
    k = torch.cat([halves, halves.pow(8)], dim=1)
    d = k.sum(-1, keepdim=True).clamp_min(1.e-8).rsqrt()
    return k * d * d.mT


def relation(basis, matrix, offsets):
    # Each channel learns a signed response to all four kernels.
    gain = (matrix + offsets).tanh()
    raw = (gain * basis).sum(1)
    sym = (raw + raw.mT) * .5
    # D >= absolute row sums, hence spectral radius is at most .90.
    inv = sym.abs().sum(-1, keepdim=True).clamp_min(1.).rsqrt()
    return .90 * (inv * sym * inv.mT)


def norm(x):
    return x.norm(dim=(-2, -1), keepdim=True)


def move(u, r):
    v = u + r @ u
    return v * (norm(u) / norm(v).clamp_min(1.e-30))


class Bank(nn.Module):
    def __init__(self, projections):
        super().__init__()
        self.layers = projections  # ordinary list, weights remain part of the base model
        w = self.stack().detach()
        n, c, _ = w.shape
        self.matrix = nn.Parameter(w.new_zeros(n,4,1,1))
        self.offsets = nn.Parameter(w.new_zeros(n,4,c,1))
        self.register_buffer("gram", w.new_zeros(n,c,c))
        self.register_buffer("basis", w.new_zeros(n,4,c,c))
        self.register_buffer("previous", torch.zeros_like(w))

    def stack(self, grad=False):
        ws = [p.weight.grad if grad else p.weight for p in self.layers]
        return torch.stack([w.T if p.columns else w for w,p in zip(ws,self.layers)])

    def graph(self):
        return relation(self.basis, self.matrix, self.offsets)

    @torch.no_grad()
    def refresh(self, window, generator):
        x = self.gram / window
        if generator is not None:
            v = torch.rand(x.shape[:2], device=x.device, generator=generator).argsort(1)
            x = x.gather(1,v.unsqueeze(2).expand_as(x)).gather(2,v.unsqueeze(1).expand_as(x))
        self.basis.copy_(kernels(x))
        self.gram.zero_()

    @torch.enable_grad()
    def feedback(self, next_grad):
        # Reconstruct the previous displacement using the still unchanged graph
        # parameters. Only differentiate this map. The base gradient is detached.
        previous_delta = -move(self.previous, self.graph())
        previous_delta.backward(next_grad.detach())

    @torch.no_grad()
    def apply_move(self, anchor):
        self.previous.copy_(anchor - self.stack())
        v = move(self.previous, self.graph())
        for w, layer in zip((anchor - v).unbind(), self.layers):
            layer.weight.copy_(w.T if layer.columns else w)


class LearnedRelations(nn.Module):
    """Model must use adaptive_transformer.block.Projection layers.
    One dense FP32 AdamW group. Call after loss.backward(), BEFORE clipping.
    Save training_state() in addition to model and base optimizer to resume.
    """
    def __init__(self, model, window=8, shuffle_seed=None):
        super().__init__()
        if window < 1:
            raise ValueError("Window must be positive")
        self.window = window
        groups = {}
        for p in model.modules():
            if isinstance(p, nn.Linear) and hasattr(p, 'columns'):
                if p.weight.dtype != torch.float32:
                    raise TypeError("FP32 required")
                key = tuple(p.weight.T.shape if p.columns else p.weight.shape)
                groups.setdefault(key, []).append(p)
        if not groups:
            raise ValueError("No channel-marked projections")
        self.banks = nn.ModuleList(Bank(group) for group in groups.values())
        self.meta = torch.optim.Adam([
            dict(params=[b.matrix for b in self.banks], lr=.06),
            dict(params=[b.offsets for b in self.banks], lr=.015)],
            betas=(.8,.95))
        self.register_buffer('completed', torch.zeros((), dtype=torch.long))
        self.rng = None if shuffle_seed is None else torch.Generator(
            device=self.banks[0].matrix.device).manual_seed(shuffle_seed)

    def training_state(self):
        return dict(controller=self.state_dict(), meta=self.meta.state_dict(),
                    window=self.window, rng=None if self.rng is None else self.rng.get_state())

    def restore(self, data):
        if self.window != data['window'] or (self.rng is None) != (data['rng'] is None):
            raise ValueError("Resume with the original window and shuffle mode")
        self.load_state_dict(data['controller'])
        self.meta.load_state_dict(data['meta'])
        if self.rng is not None:
            self.rng.set_state(data['rng'])

    @torch.no_grad()
    def step(self, opt, max_norm=1.):
        if not isinstance(opt, torch.optim.AdamW) or len(opt.param_groups) != 1:
            raise TypeError("One AdamW group required")
        group = opt.param_groups[0]
        params = set(group['params'])
        if group['maximize'] or any(p.weight not in params or p.weight.grad is None
                                    for b in self.banks for p in b.layers):
            raise ValueError("Missing projection weight or gradient, or maximizing optimizer")
        t = int(self.completed)
        grads = [b.stack(grad=True) for b in self.banks]
        if t > self.window:
            self.meta.zero_grad(set_to_none=True)
            for bank,g in zip(self.banks,grads):
                bank.feedback(g)
            self.meta.step()
        # Refresh after computing feedback on the previous basis, before observing
        # the current batch. No validation / test gradient ever enters this state.
        if t and t % self.window == 0:
            for bank in self.banks:
                bank.refresh(self.window, self.rng)
        for bank,g in zip(self.banks,grads):
            a = F.normalize(g, dim=-1)
            bank.gram.add_(a @ a.mT)
        torch.nn.utils.clip_grad_norm_(group['params'], max_norm)
        if t >= self.window:
            decay = 1 - group['lr']*group['weight_decay']
            anchors = [b.stack()*decay for b in self.banks]
        opt.step()
        if t >= self.window:
            for bank,anchor in zip(self.banks,anchors):
                bank.apply_move(anchor)
        self.completed.add_(1)
