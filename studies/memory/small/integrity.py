"""Integrity check for the complete run on FLD, before copying results."""
from pathlib import Path
from hashlib import sha256
from summarize import STEPS
import numpy as np
import torch
from evaluate import fingerprint
for folder in ('0','1'):
    d=Path('runs')/folder
    for age in STEPS:
        obj=torch.load(d/f'net_{age}.pt',map_location='cpu',weights_only=True)
        assert obj['age']==age and all(torch.isfinite(v).all() for v in obj['params'])
        assert sum(v[0].numel() for v in obj['params'])==502272
        w=obj['w']
        if age<=16384 or age>=98304: assert torch.equal(w,torch.full_like(w,1/3))
        else:
            assert torch.equal(w[2::7],w.new_tensor([0.,1.,0.]).expand_as(w[2::7]))
            assert torch.equal(w[1::7],torch.full_like(w[1::7],1/3))
        for f in d.glob(f'{age}_*.npz'):
            used=w if '_native_' in f.name else torch.full_like(w,1/3)
            with np.load(f) as z:
                assert str(z['sha'])==fingerprint(obj['params']+[used])
    for mode in ('natural','paired'):
        with np.load(d/f'90112_native_{mode}.npz') as x, np.load(d/f'90112_equal_{mode}.npz') as y:
            assert np.array_equal(x['pred'][:,1],y['pred'][:,1])
            assert np.array_equal(x['label'],y['label'])
    for t,n in enumerate((64,320,128)):
        with np.load(d/f'progress_{t}.npz') as f:
            assert f['train'].shape[0]==n
            assert np.isfinite(f['train']).all()
    print('Checkpoint verification complete',folder)
for ext in ('pt','npz'):
    with open(ext+'.sha256','w') as dest:
        for f in sorted(Path('runs').glob('*/*.'+ext)):
            print(sha256(f.read_bytes()).hexdigest(),f.as_posix(),file=dest)
