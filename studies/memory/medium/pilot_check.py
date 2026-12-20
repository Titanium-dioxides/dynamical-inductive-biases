"""No formal endpoints are read. Check engineering pilots and the small data matches."""
from dynamic import *
from pathlib import Path
from hashlib import sha256
for s in (94001,94002):
    d=Path('pilot')/str(s)
    assert (d/'done_1').exists()
    f=torch.load(d/'main_24576.pt',weights_only=True,map_location='cpu')
    assert f['seed']==s and all(torch.isfinite(v).all() for v in f['params'])
    assert torch.equal(f['w'][0],f['w'][3].flip(0)) and torch.equal(f['w'][0],f['w'][4])
    assert not f['w'][5].any()
    assert torch.equal(f['w'][1],f['w'][6])
    with np.load(d/'train_1.npz') as z:
        a=z['mixing']
        assert a.shape==(8,6,5)
        assert np.isfinite(z['train']).all()
        print('pilot',s,'activation count',int(a[:,:,1].sum()),'gain RMS',z['train'][-1,:,3])
        assert z['train'][-1,5,3]==0
if Path('old.sha').exists():
    for line in Path('old.sha').read_text().splitlines():
        s,sha=line.split()
        assert sha256(np.load(f'data/{s}.npy',mmap_mode='r')[:131072]).hexdigest()==sha
    print('original paired streams verified')
print('PASS')
