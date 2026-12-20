"""Counterfactual angle substitution, no parameter update or label fed to the controller."""
from learn import *
from isolate import Restricted
from verify import load
from extract import ridge
@torch.no_grad()
def check(seed,w):
    net=load(Trial(seed,'sum4'),f'sum4_{seed}.pt')
    k,v,y=data(np.random.default_rng([seed,919120]),'sum4',1024,'test')
    theta=net.angles()
    z=net(k,v).argmax(-1)
    net.angles=lambda:theta[:,[0,3,2,1]]
    alt=net(k,v).argmax(-1)
    assert torch.equal(z[:6],alt[:6])
    target=(-y)%4
    for i in (6,7):
        for lo,hi in [(0,16),(16,32),(32,64)]:
            mask=(y!=target)&(torch.arange(64,device='cuda')[None]>=lo)&(torch.arange(64,device='cuda')[None]<hi)
            values=[(pred[mask]==truth[mask]).float().mean().item() for pred in (z[i],alt[i]) for truth in (y,target)]
            w.writerow([seed,'sum4',ARMS[i],lo+1,hi,int(mask.sum()),*values])
    net=load(Restricted(seed,'lookup'),f'isolated/lookup_{seed}.pt')
    k,v,y=data(np.random.default_rng([seed,9123]),'lookup',0,'clean')
    z=net(k,v).argmax(-1)
    alt=net(k,v,'wrong_angle').argmax(-1)
    target=y.reshape(-1,4).roll(-1,1).reshape_as(y)
    mask=y!=target
    for i in (5,6,7):
        values=[(pred[mask]==truth[mask]).float().mean().item() for pred in (z[i],alt[i]) for truth in (y,target)]
        w.writerow([seed,'lookup','scalar_gate' if i==5 else ARMS[i],0,0,int(mask.sum()),*values])
@torch.no_grad()
def constant(w):
    # Is a zero-information constant injection on its own sufficient to produce a clock?
    x=torch.tensor([.1,-.4]*6,device='cuda').expand(M,2,96,-1)
    z=history(x,torch.zeros((M,2,96),device='cuda'))
    t=torch.arange(1,97,device='cuda')[None]
    for i in range(6):
        for c in [2,16]:
            y=t%c
            fn=ridge(z[i,:1,:48],y[:,:48],c)
            w.writerow([ARMS[i],c,*[(fn(z[i,1:,j:j+48])==y[0,j:j+48]).float().mean().item() for j in [0,48]]])
if __name__=='__main__':
    with open('interventions.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed task arm lo hi n before_true before_alternative after_true after_alternative'.split())
        for seed in SEEDS:check(seed,w)
    with open('constant.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow('arm period in_range later'.split())
        constant(w)
