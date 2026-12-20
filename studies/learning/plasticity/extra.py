"""Same experiment with a difference coordinate, independent draws and new seeds."""
import train as tr
from train import torch,np,pack,run,save,STEPS
from functools import partial
if __name__=='__main__':
    torch.set_num_threads(3)
    tr.share=partial(tr.share,rho=-.60)
    rng=np.random.default_rng(412073)
    dev=pack('dev',rng,192);gen=pack('gen',rng,192)
    allrows=[];allchecks=[];allgraphs=[]
    for seed in range(4171,4179):
        data=pack('train',np.random.default_rng(seed+780),STEPS*16)
        batches=list(zip(*(t.split(16) for t in data)))
        for arm in np.random.default_rng(seed+8822).permutation(['independent','dynamic','shuffle']):
            curve,checks,graphs=run(seed,arm,batches,dev,gen)
            label={'independent':'independent','dynamic':'contrast','shuffle':'permuted'}[arm]
            for r in curve+checks+graphs:r['arm']=label
            print(seed,label,round(curve[-1]['gen'],4),round(curve[-1]['seconds'],2),flush=True)
            allrows+=curve;allchecks+=checks;allgraphs+=graphs
            for name,records in [('curves',allrows),('checks',allchecks),('graphs',allgraphs)]:
                save('extra_'+name,records)
