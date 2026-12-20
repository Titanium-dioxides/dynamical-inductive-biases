from stories import *
import json,base64
from pathlib import Path
seed=85101
model={};tests={}
hist,_,gap,q,labels=paired(seed+41612)
for age in [256,4096,24576]:
    path=Path(f'runs/net_{seed}_{age}.npz')
    with np.load(path) as z:
        p=np.concatenate([z[f'w{i}'][3].ravel() for i in range(15)]).astype('<f4')
        model[str(age)]=dict(w=base64.b64encode(p.tobytes()).decode(),mix=z['weights'][3].tolist())
    with np.load(f'runs/scores_{seed}_{age}.npz') as z:
        tests[str(age)]=z['pred'][0,:,:,:,:,:][:,3,:,:12].tolist()
Path('embedded.json').write_text(json.dumps(dict(model=model,words=words),ensure_ascii=False),encoding='utf8')
Path('test.json').write_text(json.dumps(dict(h=hist[:,:12].tolist(),gap=gap[:12].tolist(),q=q[:12].tolist(),expect=tests)))
print('params',len(p))
