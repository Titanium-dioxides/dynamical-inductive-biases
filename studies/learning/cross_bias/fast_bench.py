"""Fresh seeds. Run separately from bench.py to isolate timing."""
import sys
import numpy as np
import torch
from bench import corpus,Net,batches,run,save,TASKS
from rule import strength,encoder_response
from packed import pack_blocks,LocalStep,DONOR_ALPHA

MODES=('base','packed','fast','opposite')
SEEDS=range(9301,9309)


def main():
    torch.set_num_threads(1)
    assert strength(encoder_response())==DONOR_ALPHA
    train,hold=corpus()
    torch.optim.AdamW(Net('sort',48).parameters())
    count=0
    for seed in SEEDS:
        rng=np.random.default_rng(seed+903413)
        for task in rng.permutation(TASKS):
            data=batches(train,seed,task)
            for mode in rng.permutation(MODES):
                def configure(net):
                    if mode=='base':return
                    pack_blocks(net.blocks)
                def control(net):
                    if mode in ('base','packed'):return None
                    return LocalStep(net.blocks,DONOR_ALPHA if mode=='fast' else -DONOR_ALPHA)
                rows=run(seed,task,48,mode,data,hold[task],None,control,configure)
                save('fast_curves',rows,count>0)
                count+=1
                r=rows[-1]
                print(count,seed,task,mode,round(r['loss'],4),round(r['seconds'],3),flush=True)


if __name__=='__main__':
    main()
