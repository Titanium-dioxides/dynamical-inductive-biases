import tempfile
from train import train
from model import *
from check import check
check()
root=Path(tempfile.mkdtemp(prefix='smoke_',dir='.'))
for d,stop in [('full',None),('restart',96),('restart',None)]:
    train(96001,root/d,True,stop)
def load(run):
    return torch.load(root/run/'96001/resume.pt',map_location='cpu',weights_only=True)
x,y=load('full'),load('restart')
for a,b in zip(x['p'],y['p']):assert torch.equal(a,b)
for a,b in zip(x['adam'],y['adam']):
    for u,v in zip(a,b):assert torch.equal(u,v)
assert x['history']==y['history'] and torch.equal(x['state'],y['state'])
assert (root/'full/96001/eval_224.json').read_bytes()==(root/'restart/96001/eval_224.json').read_bytes()
print('PASS resume, optimizer, history, eval')
