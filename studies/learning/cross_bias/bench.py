"""Paired transfer tests. See PLAN.md for fixed protocol."""
from pathlib import Path
import csv,sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rule import FrozenUpdate,encoder_response,strength
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'adaptive_transformer'))
from block import AdaptiveTransformerBlock
B=32
STEPS=160
TASKS=('digits','sort','recall')
MODES=('base','transfer','tile')
WIDTHS=(48,96)


class Net(nn.Module):
    def __init__(self,task,d):
        super().__init__()
        self.task=task
        if task=='digits':
            self.embed=nn.Linear(8,d)
        elif task=='sort':
            self.embed=nn.Embedding(10,d)
        else:
            self.embed=nn.Embedding(16,d)
            self.value=nn.Embedding(17,d)
        if task!='recall':
            self.pos=nn.Parameter(torch.randn(1,8 if task=='digits' else 10,d)*.5)
        self.blocks=nn.ModuleList(AdaptiveTransformerBlock(d,4,2*d,dropout=0.) for _ in range(2))
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,16 if task=='recall' else 10))

    def forward(self,x):
        if self.task=='recall':
            h=self.embed(x[...,0])+self.value(x[...,1])
        else:
            h=self.embed(x)+self.pos
        for layer in self.blocks:
            h=layer(h)
        if self.task=='digits':h=h.mean(1)
        if self.task=='recall':h=h[:,-1]
        return self.head(h)


def synth(task,n,rng):
    if task=='sort':
        x=rng.integers(0,10,(n,10))
        y=np.sort(x,axis=1)
    else:
        keys=rng.random((n,16)).argsort(axis=1)[:,:5]
        vals=rng.random((n,16)).argsort(axis=1)[:,:5]
        q=rng.integers(0,5,n)
        x=np.empty((n,6,2),np.int64)
        x[:,:5,0]=keys
        x[:,:5,1]=vals
        x[:,5,0]=keys[np.arange(n),q]
        x[:,5,1]=16
        y=vals[np.arange(n),q]
    return torch.from_numpy(x).long(),torch.from_numpy(y).long()


def corpus():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    x,y=load_digits(return_X_y=True)
    a,b=train_test_split(np.arange(len(x)),test_size=320,random_state=77135,stratify=y)
    def pack(i):
        return torch.tensor(x[i].reshape(-1,8,8)/8.-1.,dtype=torch.float32),torch.tensor(y[i]).long()
    hold={'digits':pack(b)}
    for k,task in enumerate(TASKS[1:]):
        hold[task]=synth(task,320,np.random.default_rng(85149+k))
    return pack(a),hold


def batches(train,seed,task):
    rng=np.random.default_rng(seed+839)
    if task=='digits':
        n=len(train[0])
        index=np.concatenate([rng.permutation(n) for _ in range((B*STEPS+n-1)//n)])[:B*STEPS]
        data=[a[index] for a in train]
    else:
        data=synth(task,B*STEPS,rng)
    return list(zip(*(a.split(B) for a in data)))


def ce(z,y):
    return F.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())


@torch.no_grad()
def evaluate(net,hold):
    x,y=hold
    z=net(x)
    correct=(z.argmax(-1)==y)
    return (float(ce(z,y)),float(correct.float().mean()),
            float(correct.reshape(len(y),-1).all(1).float().mean()))


def run(seed,task,d,mode,data,hold,coeff,controller=None,prepare=None):
    torch.manual_seed(seed)
    net=Net(task,d)
    if prepare is not None:
        prepare(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,betas=(.9,.98),weight_decay=.01,foreach=True)
    if controller is not None:
        ctrl=controller(net)
    else:
        ctrl=None if mode=='base' else FrozenUpdate(net.blocks,mode,coeff)
    count=sum(p.numel() for p in net.parameters())
    records=[]
    elapsed=0.
    for t in range(STEPS+1):
        if t:
            x,y=data[t-1]
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            ce(net(x),y).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if ctrl is not None:
                ctrl.step(opt)
            else:
                opt.step()
            elapsed+=time.perf_counter()-start
        if t%4==0:
            loss,acc,exact=evaluate(net,hold)
            records.append(dict(task=task,width=d,seed=seed,mode=mode,step=t,loss=loss,acc=acc,
                                exact=exact,seconds=elapsed,params=count,
                                bytes=ctrl.extra_bytes() if ctrl is not None else 0))
    return records


def save(stem,rows,append=False):
    with (ROOT/(stem+'.csv')).open('a' if append else 'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not append:w.writeheader()
        w.writerows(rows)


def main():
    torch.set_num_threads(1)
    coeff=encoder_response()
    print('Scalar',strength(coeff),flush=True)
    train,hold=corpus()
    torch.optim.AdamW(Net('sort',48).parameters())
    count=0
    for seed in range(9101,9109):
        rng=np.random.default_rng(seed+903413)
        for task in rng.permutation(TASKS):
            data=batches(train,seed,task)
            for d in rng.permutation(WIDTHS).tolist():
                for mode in rng.permutation(MODES):
                    rows=run(seed,task,d,mode,data,hold[task],coeff)
                    save('curves',rows,count>0)
                    count+=1
                    r=rows[-1]
                    print(count,seed,task,d,mode,round(r['loss'],4),round(r['seconds'],3),flush=True)


if __name__=='__main__':
    main()
