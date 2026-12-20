"""Independent post-hoc tests. Select a coordinate by its learned angles only, then ablate its rotation."""
from learn import *
from isolate import Restricted,labels

def load(net,path):
    net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
    return net.eval()
@torch.no_grad()
def math_check(seed,task,w):
    net=load(Trial(seed,task),f'{task}_{seed}.pt')
    k,v,y=data(np.random.default_rng([seed,211118]),task,1024,'validation')
    angles=net.angles()[6].cpu().numpy().astype(float)
    increments=np.arange(4) if task=='sum4' else np.array([1,0,0,0])
    target=increments*math.pi/2
    def err(j,sgn):
        return np.abs(np.angle(np.exp(1j*(angles*j-sgn*target)))).mean()
    error,j,sign=min((err(i,s),i,s) for s in [-1,1] for i in range(1,7))
    base=transform.freq.clone()
    for l in [0,1,2,3,4,5,6]:
        freq=base.clone()
        if l:freq[l-1]=0
        transform.freq=freq
        pred=net(k,v)[6].argmax(-1)
        acc=(pred==y).float()
        w.writerow([seed,task,j,sign,np.degrees(error),l,acc[:,:16].mean().item(),
                    acc[:,16:32].mean().item(),acc[:,32:].mean().item(),*np.degrees(np.angle(np.exp(1j*angles*j)))])
    transform.freq=base

@torch.no_grad()
def tables(seed,w):
    net=load(Restricted(seed,'lookup'),f'isolated/lookup_{seed}.pt')
    # Only unused tables with all distinct values. Enumerate all 24 orders to remove a key-position shortcut.
    tables=np.array([t for t in test if len(set(t))==4])
    assignments=np.repeat(tables,len(ORDER),0)
    keys=np.tile(ORDER,(len(tables),1))
    vals=np.take_along_axis(assignments,keys,1)
    y=torch.tensor(assignments.ravel(),device='cuda')
    q=np.tile(np.arange(4),len(assignments))
    k=torch.tensor(np.column_stack([np.repeat(keys,4,0),q]),device='cuda')
    v=torch.tensor(np.column_stack([np.repeat(vals,4,0),q*0]),device='cuda')
    for mode in ('normal','off','wrong_angle','wrong_writes'):
        pred=net(k,v,mode).argmax(-1).squeeze(-1)
        hits=(pred==y).float()
        for i,arm in enumerate(labels):
            w.writerow([seed,arm,mode,len(tables),hits[i].mean().item(),hits[i].view(-1,4).prod(1).mean().item()])
if __name__=='__main__':
    with open('harmonic_test.csv','x',newline='') as f,open('balanced_test.csv','x',newline='') as g:
        w,c=csv.writer(f),csv.writer(g)
        w.writerow('seed task selected sign mae_deg disabled d1 d2 d3 deg0 deg1 deg2 deg3'.split())
        c.writerow('seed arm mode tables accuracy all4'.split())
        for seed in SEEDS:
            for task in ('count4','sum4'):math_check(seed,task,w)
            tables(seed,c)
            print(seed,'done')
