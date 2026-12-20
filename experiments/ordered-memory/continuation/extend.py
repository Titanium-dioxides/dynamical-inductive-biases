"""Exploratory continuation of the five paired arms. Run from the copied locked directory."""
import os, json, subprocess, hashlib
from pathlib import Path
import torch
import numpy as np
import train

seed = 95101
start = 393216
end = 786432
folder = Path('runs') / str(seed)
source_hash = '49c07997354466c23cff67d28e1eab0696ca009b7fbad08d171baf41529da561'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '3' and torch.cuda.device_count() == 1
assert train.TOTAL == start and train.WINDOW == 2048
for lock in ['locked.sha256', 'extension.sha256']:
    subprocess.run(['sha256sum', '--quiet', '-c', lock], check=True)
assert train.digest() == Path('origin/done').read_text()
snap = folder/'resume.pt'
assert snap.is_file()
ck = torch.load(snap, map_location='cpu', weights_only=True)
step = ck['t']
assert start <= step <= end and step % train.WINDOW == 0
assert ck['seed'] == seed and ck['sig'] == train.digest()
assert len(ck['p']) == len(ck['adam']) and all(m[0].item()==step for m in ck['adam'])
assert len(ck['history']) == step // train.WINDOW and ck['history'][-1]['step']==step
if step == start:
    assert hashlib.sha256(snap.read_bytes()).hexdigest()==source_hash
for k in ['a','ema','prev','state']:
    assert torch.isfinite(ck[k]).all()
def hashes(index):
    text,mask = train.stream(seed,index,train.WINDOW)
    return {k: hashlib.sha256(x.tobytes()).hexdigest() for k,x in [('text_sha',text),('mask_sha',mask)]}
assert all(ck['history'][-1][k]==v for k,v in hashes(step//train.WINDOW-1).items())
if step < end:
    nxt = hashes(step//train.WINDOW)
    assert all(h['text_sha'] != nxt['text_sha'] for h in ck['history'])
    train.record(dict(start=step, **nxt),folder/'next_window.json')
print('verified', seed, 'step', step, 'GPU',os.environ['CUDA_VISIBLE_DEVICES'],'Adam, adaptation and stream verified',flush=True)
del ck

train.TOTAL = end
train.AGES = tuple(range(start, end+1, 65536))
original_assess = train.assess
def checked_assess(seed,p,w,dest,small):
    scores=original_assess(seed,p,w,dest,small)
    if dest.stem == 'eval_393216':
        with np.load('origin/eval_393216.npz') as ref, np.load(dest.with_suffix('.npz')) as new:
            assert set(ref.files)==set(new.files)
            for key in ref.files:
                assert np.array_equal(ref[key],new[key]), key
        old=json.loads(Path('origin/eval_393216.json').read_text())['metrics']
        assert all(np.allclose(scores[k],old[k],atol=1e-5,rtol=1e-6) for k in old)
        Path('baseline.ok').write_text('Recovered predictions and weights match source.\n')
        print('baseline matches original predictions and mixture',flush=True)
    print('continuation',dest.stem,'place',scores['carry_place'],'clear',scores['clear_place'],flush=True)
    return scores
train.assess = checked_assess
if not Path('baseline.ok').exists():
    assert step == start and not (folder/'eval_393216.json').exists()
train.train(seed)
assert Path('baseline.ok').exists()
assert (folder/'done').read_text()==train.digest()
assert all((folder/f'eval_{t}.json').exists() and (folder/f'eval_{t}.npz').exists() for t in train.AGES)
print('Extension completed',seed,end,flush=True)
