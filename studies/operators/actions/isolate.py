"""Post-hoc channel isolation: values cannot encode keys. Same top projection, head and paired examples."""
import learn as l
from learn import torch,nn,F,math,np,Path,SEEDS,csv,K,M,RHO
from geometry import history
labels=['ema','rotation','shear','reflection','mixed','scalar_gate','upper','relative']
class Restricted(l.Trial):
    def __init__(self,seed,task):
        super().__init__(seed,task)
        self.low=l.whiten(self.low.view(4,4,-1).mean(0))
        self.low=self.low.repeat(4,1)
    def forward(self,key,val,mode='normal'):
        v=(self.low@self.write+self.bias).tanh()
        a=self.angles()[:,key]
        q=v[:,key[:,:-1]*4+val[:,:-1]]
        if mode=='wrong_angle':
            a=torch.cat((a[:,:,:-1],self.angles()[:,(key[:,-1:]+1)%4]),2)
        if mode=='wrong_writes':
            a=torch.cat((self.angles()[:,(key[:,:-1]+1)%4],a[:,:,-1:]),2)
        if mode=='off':a=a*0
        z=history(torch.cat((q,torch.zeros_like(q[:,:,-1:])),2),a,mode=='off')[:,:,-1]/RHO
        # Equal scalar controller budget. Multiply both coordinates by cos(k*a)
        # on write and read, without any cross-coordinate rotation.
        phi=a[5,:,:,None]*l.transform.freq
        side=phi.cos().repeat_interleave(2,-1)
        t=torch.arange(q.size(2)-1,-1,-1,device='cuda')
        gate=((RHO**t)[None,:,None]*q[5]*side[:,:-1]).sum(1)*side[:,-1]*(1-RHO)
        z=torch.cat([z[:5],gate[None],z[6:]],0)
        context=(self.top@self.query)[:,key[:,-1]].tanh()
        z=torch.cat((z/(1-RHO),context),-1)
        return (F.gelu(z@self.hid+self.bias2)@self.out).unsqueeze(2)

@torch.no_grad()
def audit(net,seed,task,steps,writer):
    if not steps:return
    for case in ('clean','rewrite'):
        k,v,y=l.data(np.random.default_rng(2571+seed),task,1,case)
        assert torch.equal(net.low[:4],net.low[4:8])
        for mode in ('normal','off','wrong_angle','wrong_writes'):
            pred=net(k,v,mode).argmax(-1)
            assert torch.equal(pred,net(k,torch.cat([v[:,:-1],(v[:,-1:]+1)%4],1),mode).argmax(-1))
            if mode=='normal':baseline=pred
            if mode in ('wrong_writes','wrong_angle'):assert torch.equal(baseline[:5],pred[:5])
            hit=(pred==y).float().reshape(M,-1,4)
            for i,arm in enumerate(labels):
                writer.writerow([seed,case,arm,mode,hit[i].mean().item(),hit[i].prod(-1).mean().item(),*net.angles()[i].tolist()])
            if mode=='normal':
                print(seed,case,hit.mean((1,2)).cpu().numpy().round(3),flush=True)
                np.savez_compressed(f'isolate_{seed}_{case}.npz',key=k.cpu().numpy(),val=v.cpu().numpy(),target=y.cpu().numpy(),pred=pred.cpu().numpy())
if __name__=='__main__':
    import os
    Path('isolated').mkdir(exist_ok=True)
    for s in SEEDS:
        f=Path(f'isolated/features_{s}.pt')
        if not f.exists():f.symlink_to('../'+f.name)
    os.chdir('isolated')
    l.Trial=Restricted
    l.evaluate=audit
    with open('isolated.csv','x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('seed kind arm mode accuracy all4 a0 a1 a2 a3'.split())
        for s in SEEDS:
            l.fit(s,'lookup',1600,writer)
            f.flush()
