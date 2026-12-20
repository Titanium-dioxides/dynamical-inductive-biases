"""Freeze the learned relation policy, replacing all optimizer history and base weights."""
from pathlib import Path
import time
import torch
import numpy as np
import run
from controller import LearnedRelations

ROOT=Path(__file__).resolve().parent


class Frozen(LearnedRelations):
    def __init__(self, net, donor):
        super().__init__(net)
        with torch.no_grad():
            for key,param in self.named_parameters():
                param.copy_(donor[key])
        self.requires_grad_(False)

    @torch.no_grad()
    def step(self,opt,max_norm=1.):
        t=int(self.completed)
        group=opt.param_groups[0]
        for bank in self.banks:
            if t and t%self.window==0:
                bank.refresh(self.window,None)
            a=torch.nn.functional.normalize(bank.stack(grad=True),dim=-1)
            bank.gram.add_(a@a.mT)
        torch.nn.utils.clip_grad_norm_(group['params'],max_norm)
        if t>self.window:
            decay=1-group['lr']*group['weight_decay']
            anchors=[b.stack()*decay for b in self.banks]
        opt.step()
        if t>self.window:
            for bank,anchor in zip(self.banks,anchors):
                bank.apply_move(anchor)
        self.completed.add_(1)


def main():
    torch.set_num_threads(3)
    ckpt=torch.load(ROOT/'example.pt',map_location='cpu',weights_only=True)
    assert ckpt['seed']==7901
    donor=ckpt['controller']['controller']
    rng=np.random.default_rng(791734)
    dev,gen=run.pack('dev',rng,192),run.pack('gen',rng,192)
    records=[]
    for seed in range(7902,7909):
        data=run.pack('train',np.random.default_rng(seed+780),3072)
        batches=list(zip(*(a.split(16) for a in data)))
        torch.manual_seed(seed)
        net=run.convert(run.m.Model().eval())
        opt=run.optimizer(net)
        ctrl=Frozen(net,donor)
        assert int(ctrl.completed)==0 and all(not b.gram.any() for b in ctrl.banks)
        elapsed=0.
        for t in range(193):
            if t:
                x,ins,y=batches[t-1]
                start=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                run.ce(net(x,ins),y).backward()
                ctrl.step(opt)
                elapsed+=time.perf_counter()-start
            if t%16==0:
                g,gt,ge=run.evaluate(net,gen)
                d,dt,de=run.evaluate(net,dev)
                records.append(dict(seed=seed,mode='frozen',step=t,gen=g,dev=d,
                               gen_tok=gt,dev_tok=dt,gen_exact=ge,dev_exact=de,seconds=elapsed))
        assert all(torch.equal(p,donor[k]) for k,p in ctrl.named_parameters())
        run.save('transfer',records)
        print(seed,g,elapsed,flush=True)


if __name__=='__main__':
    main()
