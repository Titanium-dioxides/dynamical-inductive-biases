"""Paired ablation of trainable channel offsets."""
import run
import numpy as np
import torch


class MatrixOnly(run.LearnedRelations):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for bank in self.banks:
            bank.offsets.requires_grad_(False)


def main():
    torch.set_num_threads(3)
    rng=np.random.default_rng(791734)
    dev,gen=run.pack('dev',rng,192),run.pack('gen',rng,192)
    outputs=[]
    for seed in range(7901,7909):
        data=run.pack('train',np.random.default_rng(seed+780),3072)
        batches=list(zip(*(a.split(16) for a in data)))
        torch.manual_seed(seed)
        net=run.convert(run.m.Model().eval())
        ctrl=MatrixOnly(net)
        opt=run.optimizer(net)
        for t in range(193):
            if t:
                x,ins,y=batches[t-1]
                opt.zero_grad(set_to_none=True)
                run.ce(net(x,ins),y).backward()
                ctrl.step(opt)
            if t%16==0:
                g,gt,ge=run.evaluate(net,gen)
                d,dt,de=run.evaluate(net,dev)
                outputs.append(dict(seed=seed,mode='matrix',step=t,gen=g,dev=d,gen_tok=gt,
                                    dev_tok=dt,gen_exact=ge,dev_exact=de))
        assert all(b.offsets.count_nonzero()==0 for b in ctrl.banks)
        run.save('ablation',outputs)
        print(seed,round(g,5),flush=True)


if __name__=='__main__':
    main()
