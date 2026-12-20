from pathlib import Path
import sys,tarfile,io,math,csv
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'fld_atg'/'cogs1'
sys.path.insert(0,str(BASE))
import model as m
m.DATA=BASE/'COGS-main'/'data'
torch.set_num_threads(3)
BLOCKS=['enc.0.selfatt','enc.1.selfatt','dec.0.selfatt','dec.0.mem','dec.1.selfatt','dec.1.mem']

def snapshots():
    with tarfile.open(BASE/'trajectory_weights.tar.gz','r|gz') as ar:
        for item in ar:
            if not item.name.endswith('.pt'):continue
            seed=int(item.name.split('/')[-2])
            step=int(item.name[-7:-3])
            if step==1000:
                torch.manual_seed(seed)
                yield seed,0,m.Model().state_dict()
            yield seed,step,torch.load(io.BytesIO(ar.extractfile(item).read()),map_location='cpu',weights_only=True)

def factors(s,block,kind):
    def weight(k):return s[block+'.'+k+'.weight']
    def rows(k):
        return torch.cat([weight(k),s[block+'.'+k+'.bias'][:,None]],1)
    a,b=(rows('v'),weight('o').T) if kind=='vo' else (rows('q'),rows('k'))
    return a.double().reshape(4,32,-1),b.double().reshape(4,32,-1)
def stat(a,b):
    x=a@a.mT
    y=b@b.mT
    def unit(t):
        u=t-t.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None]*torch.eye(32)
        return torch.nn.functional.normalize(u.flatten(1))
    return dict(corr=(unit(x)*unit(y)).sum(-1).mean().item(),
        ratio=(a.norm(dim=(1,2))/b.norm(dim=(1,2))).log().mean().exp().item(),
        shape=(torch.linalg.eigvalsh(x).amax(1)/x.diagonal(dim1=1,dim2=2).mean(-1)).mean().item())

def save(stem,rows):
    with (ROOT/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    data=[]
    for seed,step,s in snapshots():
        for block in BLOCKS:
            for kind in ['vo','qk']:
                data.append(dict(seed=seed,step=step,block=block,kind=kind,**stat(*factors(s,block,kind))))
    save('survey',data)
    for key in ['corr','ratio','shape']:
        for kind in ['vo','qk']:
            print(key,kind)
            for step in [0,1000,3000,6000]:
                print(step,np.mean([r[key] for r in data if r['kind']==kind and r['step']==step],axis=0).round(3),np.array([r[key] for r in data if r['kind']==kind and r['step']==step]).reshape(16,6).mean(0).round(3))
