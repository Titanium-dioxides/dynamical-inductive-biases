"""Test whether a smaller FF layer with the transferred bias can replace a larger baseline."""
import torch
import numpy as np
from torch import nn
from bench import Net,save,run,TASKS,batches,corpus
from packed import LocalStep,pack_blocks


@torch.no_grad()
def narrow(net):
    pack_blocks(net.blocks)
    for b in net.blocks:
        a,c=b.ff[1],b.ff[4]
        u,v=nn.Linear(96,128),nn.Linear(128,96)
        u.weight.copy_(a.weight[:128])
        u.bias.copy_(a.bias[:128])
        v.weight.copy_(c.weight[:,:128]*1.5**.5)
        v.bias.copy_(c.bias*1.5**.5)
        b.ff[1]=u
        b.ff[4]=v


def main():
    torch.set_num_threads(1)
    train,hold=corpus()
    torch.optim.AdamW(Net('sort',96).parameters())
    count=0
    for seed in range(9501,9509):
        rng=np.random.default_rng(seed+903413)
        for task in rng.permutation(TASKS):
            data=batches(train,seed,task)
            for mode in rng.permutation(('base','narrow','lean')):
                def control(net):
                    if mode=='lean':return LocalStep(net.blocks)
                rows=run(seed,task,96,mode,data,hold[task],None,control,
                         None if mode=='base' else narrow)
                save('lean_curves',rows,count>0)
                count+=1
                r=rows[-1]
                print(count,seed,task,mode,round(r['loss'],4),round(r['seconds'],3),flush=True)


if __name__=='__main__':
    main()
