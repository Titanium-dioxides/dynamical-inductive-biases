"""Separate input-independent response geometry from input-specific alignment."""
from measure import *
def run():
    seq=stream('monitor',39002,128)
    m=CausalLM().to(dev).eval().requires_grad_(False)
    for seed in range(10205,10209):
        out=[]
        for t in steps:
            m.load_state_dict(torch.load(f'states/{seed}_{t}.pt',map_location=dev,weights_only=True))
            means=[]
            for u in seq.split(16):
                a,_,_=grads(m,u[:,:32],u[:,32])
                v=F.normalize(a,dim=-1)
                means.append(torch.stack([v@v.mT,v@v.roll(1,0).mT],1))
            z=torch.cat(means)
            out.append(z.cpu().numpy())
        ref=np.load(f'measure_{seed}.npz')['monitor']
        assert abs(np.array(out)[:,:,0]-ref).max()<1.e-6
        np.savez_compressed(f'specific_{seed}.npz',graphs=np.array(out))
        print('done',seed,flush=True)
if __name__=='__main__':run()
