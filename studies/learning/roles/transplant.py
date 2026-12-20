"""Portable four-block version of the tested parameter-free gradient intervention.

Place table.json alongside this file. Existing blocks must have the pre-norm
interfaces in layer.py. To use with other stacks, call .read on each reader's
input only, preserving the ungated residual connection and list of branch writes.
"""
import json
from pathlib import Path
import torch
from torch import nn

class _BranchRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weights, *previous):
        ctx.save_for_backward(weights)
        return h

    @staticmethod
    def backward(ctx, grad):
        (weights,) = ctx.saved_tensors
        return grad, None, *(grad*w for w in weights.unbind())

class StageRouting(nn.Module):
    """No parameters. Call set_step before forward, once per optimizer step.

    completed is zero-based. Do not change the step between forward and backward.
    This custom backward intentionally modifies the gradient of the given model.
    Disable it for inference and for ordinary derivatives of the original loss.
    """
    def __init__(self, table=None, mode='extracted'):
        super().__init__()
        spec=json.loads(Path(table or Path(__file__).with_name('table.json')).read_text())['tasks']['lm']
        self.mode=mode
        if mode not in ('extracted','fixed','backwards','amplify','uniform','constant','disabled','peak_scalar'):
            raise ValueError(mode)
        name='static' if mode in ('constant','fixed') else 'dynamic'
        basis=torch.tensor(spec['tables'][name],dtype=torch.float32)
        matrix=basis@basis.mT
        ids=torch.arange(8)//2
        allowed=ids[:,None]>ids[None,:]
        if mode=='peak_scalar':
            matrix=matrix[:,allowed].mean(-1).max().expand_as(matrix)
        elif mode in ('constant','uniform'):
            matrix=matrix[:,allowed].mean(-1)[:,None,None].expand_as(matrix)
        if mode=='disabled':matrix=torch.zeros_like(matrix)
        matrix=matrix*(1 if mode=='amplify' else -1)
        self.register_buffer('grid',matrix*allowed,persistent=False)
        self.register_buffer('delta',torch.zeros(8,8),persistent=False)
        self.bounds=spec['bounds']
        self.stage=-1

    @torch.no_grad()
    def set_step(self,completed,total):
        if not 0<=completed<total:raise ValueError('Expected 0 <= completed < total')
        t=total-1-completed if self.mode=='backwards' else completed
        k=sum(t*self.bounds[-1]>=total*v for v in self.bounds[1:-1])
        if k!=self.stage:
            self.delta.copy_(self.grid[k])
            self.stage=k
        return k

    def read(self,h,writes):
        j=len(writes)
        if not self.training or not torch.is_grad_enabled() or self.mode=='disabled':return h
        if self.stage<0:raise RuntimeError('Call set_step before training')
        if j>=8:raise ValueError('Transferred table covers exactly four blocks')
        n=2*(j//2)
        if not n:return h
        return _BranchRead.apply(h,self.delta[j,:n],*writes[:n])

    def forward(self,blocks,h,mask):
        if len(blocks)!=4:raise ValueError('Use four pre-norm Transformer blocks')
        writes=[]
        for b in blocks:
            a=b.selfatt(b.pre(self.read(h,writes)),mask)
            writes.append(a)
            h=h+a
            f=b.ff(self.read(h,writes))
            writes.append(f)
            h=h+f
        return h
