from pathlib import Path
import hashlib
import numpy as np
def audit():
    for f in ['training.sha256','code.sha256','runs.sha256']:
        n=0
        for line in open(f):
            digest,name=line.split()
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
            n+=1
        print(f,n,'files verified')
    dig=[]
    for d in [64,128]:
        z=np.load(f'runs/trace_{d}.npz')
        assert z['trace'].shape==(49152,3,9)
        assert z['gates'].shape[0]==192 and z['dynamics'].shape[0]==1536
        dig.append(str(z['data']))
        with np.load(f'runs/net_{d}_0.npz') as net:
            for k in range(15):
                a=net[f'w{k}']
                assert (a[::3]==a[1::3]).all() and (a[::3]==a[2::3]).all()
            print(d,sum(net[f'w{k}'][0].size for k in range(15))+9,'parameters per model')
        for age in [0,1024,4096,12288,24576,36864,49152]:
            with np.load(f'runs/eval_{d}_{age}.npz') as e:
                assert np.isfinite(e['grad']).all() and (e['grad'][:,::3,:,2]==0).all()
                assert (e['base32'][::3,0]==e['base32'][::3,1]).all()
                assert (e['target']==e['target'][:,::-1,:,::-1]).all()
                assert str(e['digest'])==hashlib.sha256(Path(f'runs/net_{d}_{age}.npz').read_bytes()).hexdigest()
    assert dig[0]==dig[1]
    z=np.load('runs/rep0/tracking.npz')
    assert float(z['maxerr'])==0
    for part in range(3):
        with np.load(f'runs/rep{part}/orbit_eval.npz') as e:
            assert e['base'].shape==(9,512,160,2)
            assert np.array_equal(e['base'][::3],e['shuffle'][::3])
            assert (e['target'][::3]==e['target'][1::3]).all()
            assert (e['target'][::3]==e['target'][2::3]).all()
        with np.load(f'runs/rep{part}/flip.npz') as e:
            y=e['target']
            assert ((y[:,:,0]+1)%16==y[:,:,1]).all()
    print('Checkpoint, pairing, no-history gradient and replay checks passed')
if __name__=='__main__':audit()
