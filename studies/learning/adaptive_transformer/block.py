"""Pre-norm Transformer with optional, training-only control of AdamW updates."""
import torch
from torch import nn
from torch.nn import functional as F


class Projection(nn.Linear):
    """Mark the channel axis without modifying forward, gradients or state keys."""
    def __init__(self, inputs, outputs, *, columns=False):
        super().__init__(inputs, outputs)
        self.columns = columns


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.q, self.k, self.v = [Projection(width, width) for _ in range(3)]
        self.o = Projection(width, width, columns=True)

    def forward(self, x, memory, mask=None, causal=False):
        def split(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(memory)), split(self.v(memory)),
            attn_mask=mask, is_causal=causal)
        return self.o(a.transpose(1, 2).flatten(2))


class AdaptiveTransformerBlock(nn.Module):
    """Batch-first encoder or causal decoder with cross attention. True = allowed."""
    def __init__(self, width, heads, hidden, decoder=False, dropout=0.1):
        super().__init__()
        self.decoder = decoder
        self.selfatt = Attention(width, heads)
        self.pre = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        if decoder:
            self.mem = Attention(width, heads)
            self.mid = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.LayerNorm(width), Projection(width, hidden),
                                nn.GELU(), nn.Dropout(dropout),
                                Projection(hidden, width, columns=True))

    def forward(self, h, mask=None, m=None, block=False, trace=None, swap=False):
        if block or trace is not None or swap:
            raise ValueError("Diagnostic interventions are not supported")
        if self.decoder != (m is not None):
            raise ValueError("Only decoder blocks require encoder memory")
        q = self.pre(h)
        h = h + self.drop(self.selfatt(q, q, None if self.decoder else mask, self.decoder))
        if self.decoder:
            h = h + self.drop(self.mem(self.mid(h), m, mask))
        return h + self.drop(self.ff(h))


def partners(sim, threshold):
    scores = sim.clone()
    scores.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    best, index = scores.max(-1)
    i = torch.arange(scores.shape[1], device=scores.device).expand_as(index)
    return torch.where((best > threshold) & (index.gather(1, index) == i), index, i)


def norm(x):
    return x.norm(dim=(1, 2), keepdim=True)


def contrast(u, edge, rho):
    ids = torch.arange(edge.size(1), device=u.device)
    peer = u.gather(1, edge.unsqueeze(-1).expand_as(u))
    v = u - rho * peer * (edge != ids).unsqueeze(-1)
    return v * (norm(u) / norm(v).clamp_min(1e-30))


class _Bank(nn.Module):
    """Batch equally shaped projections. Only training state is checkpointed here."""
    def __init__(self, projections):
        super().__init__()
        self.projections = projections  # Plain list, weights belong to the Transformer.
        w = self.stack()
        n, c, d = w.shape
        self.register_buffer('gram', w.new_zeros(n, c, c))
        self.register_buffer('edge', torch.arange(c, device=w.device).repeat(n, 1))
        self.register_buffer('previous', torch.zeros_like(w))
        self.register_buffer('gain', w.new_zeros(n))
        self.register_buffer('score', w.new_zeros(n))
        self.register_buffer('enabled', torch.zeros(n, dtype=torch.bool, device=w.device))

    def stack(self, grad=False):
        weights = [p.weight.grad if grad else p.weight for p in self.projections]
        return torch.stack([w.T if p.columns else w for p, w in zip(self.projections, weights)])

    def observe(self, decay, feedback):
        g = self.stack(grad=True)
        a = F.normalize(g, dim=-1)
        self.gram.add_(a @ a.mT)
        if feedback:
            self.gain.add_((self.previous * (g / norm(g).clamp_min(1e-30))).sum((1, 2)))
        return self.stack() * decay

    def apply_update(self, anchor, rho, adaptive):
        vanilla = self.stack()
        u = anchor - vanilla
        v = contrast(u, self.edge, rho)
        if adaptive:
            # Candidate direction difference normalized by the common Frobenius norm.
            self.previous.copy_((v - u) / norm(u).clamp_min(1e-30))
        new = torch.where(self.enabled[:, None, None], anchor - v, vanilla)
        for p, w in zip(self.projections, new.unbind()):
            p.weight.copy_(w.T if p.columns else w)

    def refresh(self, t, window, threshold, mode, delay):
        self.edge.copy_(partners(self.gram / window, threshold))
        self.gram.zero_()
        if mode == 'adaptive':
            if t > window:
                count = window - 1 if t == 2 * window else window
                self.score.lerp_(self.gain / count, .5)
                self.gain.zero_()
                self.enabled.copy_(self.score > 0)
        else:
            self.enabled.fill_(mode == 'always' or t >= delay)


class UpdateController(nn.Module):
    """Call step(optimizer) in place of optimizer.step(). Construct after model.to().
    Save this module's state_dict alongside the model and optimizer to resume training.
    Dense FP32, single AdamW parameter group, no closure/AMP or skipped gradients.
    """
    def __init__(self, model, mode='adaptive', window=8, rho=.6, threshold=.2, delay=64):
        super().__init__()
        if mode not in ('always', 'delayed', 'adaptive') or window < 2 or not 0 <= rho < 1:
            raise ValueError("Invalid control configuration")
        self.mode, self.window, self.rho = mode, window, rho
        self.threshold, self.delay = threshold, delay
        grouped = {}
        for p in model.modules():
            if isinstance(p, Projection):
                if p.weight.dtype != torch.float32:
                    raise TypeError("Use FP32 projection weights")
                shape = tuple(p.weight.T.shape if p.columns else p.weight.shape)
                grouped.setdefault(shape, []).append(p)
        if not grouped:
            raise ValueError("No Projection layers found")
        self.banks = nn.ModuleList([_Bank(items) for items in grouped.values()])
        self.register_buffer('completed', torch.zeros((), dtype=torch.long, device='cpu'))

    @torch.no_grad()
    def step(self, optimizer):
        if not isinstance(optimizer, torch.optim.AdamW) or len(optimizer.param_groups) != 1:
            raise TypeError("Expected one AdamW group")
        group = optimizer.param_groups[0]
        params = set(group['params'])
        if group['maximize'] or any(p.weight not in params or p.weight.grad is None
                                    for bank in self.banks for p in bank.projections):
            raise ValueError("All marked weights need gradients and a minimizing AdamW")
        t = int(self.completed) + 1
        decay = 1 - group['lr'] * group['weight_decay']
        adaptive = self.mode == 'adaptive'
        anchors = [b.observe(decay, adaptive and t > self.window + 1) for b in self.banks]
        optimizer.step()
        if t > self.window:
            for b, anchor in zip(self.banks, anchors):
                b.apply_update(anchor, self.rho, adaptive)
        if t % self.window == 0:
            for b in self.banks:
                b.refresh(t, self.window, self.threshold, self.mode, self.delay)
        self.completed.add_(1)
