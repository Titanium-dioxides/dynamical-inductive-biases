"""Paired derivatives, measured independently of the output classifier."""
from pathlib import Path
import sys,csv
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'backprop_probe'))
from survey import snapshots,m

def save(stem,rows):
    with (HERE/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def corpus(split):
    names=Counter()
    verbs=Counter()
    for x,y,_ in m.rows('train'):
        t=x.split()
        if len(t)==4 and t[0].istitle() and t[2].istitle() and '. agent' in y and '. theme' in y:
            names.update([t[0],t[2]])
            verbs.update([(t[1],y.split()[0])])
    pool=[k for k,_ in names.most_common(72)][split::2]
    acts=[k for k,_ in verbs.most_common(32)][split::2]
    v=m.vocab()
    rng=np.random.default_rng(48241+split)
    data=[]
    # 10 queried names, each in two roles in four unrelated contexts.
    for j in range(10):
        for r in range(2):
            for c in range(4):
                name=pool[j]
                other=rng.choice(pool[10:])
                a,b=(name,other) if r==0 else (other,name)
                form,stem=acts[(4*r+c+j)%len(acts)]
                text=f'{a} {form} {b} .'
                prefix=f'{stem} . agent ( x _ 1 ,'
                if r:prefix+=f' {a} ) AND {stem} . theme ( x _ 1 ,'
                data.append((j,r,c,text,prefix,v[name]))
    x=torch.tensor([[v[w] for w in row[3].split()] for row in data])
    inp=torch.zeros(len(data),20,dtype=torch.long)
    idx=[]
    for i,row in enumerate(data):
        t=[m.BOS]+[v[w] for w in row[4].split()]
        idx.append(len(t)-1)
        inp[i,:len(t)]=torch.tensor(t)
    n,r,c=[torch.tensor(col) for col in list(zip(*data))[:3]]
    assert len(set(pool))==36
    masks={}
    for a in (True,False):
        for b in (True,False):
            label=('same' if a else 'diff')+'_'+('same' if b else 'diff')
            masks[label]=((n[:,None]==n)==a)&((r[:,None]==r)==b)&(c[:,None]!=c)&(x[:,None,1]!=x[:,1])&(x[torch.arange(len(r)),2-2*r][:,None]!=x[torch.arange(len(r)),2-2*r])
    return x,inp,torch.tensor(idx),x[torch.arange(len(r)),2*r],2*r,masks

def describe(g,masks):
    u=F.normalize(g.flatten(1).double(),dim=1,eps=1e-28)
    z=u@u.T
    out={}
    for k,mk in masks.items():
        out[k]=float(z[mk].mean())
        out[k+'_abs']=float(z[mk].abs().mean())
        out[k+'_neg']=float(z[mk].lt(0).float().mean())
    return out

def measure(net,pack,seed,step):
    x,inp,idx,y,pos,masks=pack
    N=len(idx)
    acts={}
    hooks=[]
    def hook(key):
        def get(mod,args,out):acts[key]=(args[0].detach(),out)
        return get
    for key,z in net.named_modules():
        if isinstance(z,torch.nn.Linear) and (key.endswith(('.k','.v','.q','.o','.ff.1','.ff.4'))):
            hooks.append(z.register_forward_hook(hook(key)))
    src=net.embed(x)
    if hasattr(net,"lex"):net.lex=src-net.pe[:src.shape[1]]
    enc=src
    mask=x.ne(0)[:,None,None,:]
    for layer in net.enc:enc=layer(enc,mask)
    mem=net.eout(enc)
    h=net.embed(inp)
    for layer in net.dec:h=layer(h,mask,mem)
    hidden=net.dout(h[torch.arange(N),idx])
    for hand in hooks:hand.remove()
    logits=F.linear(hidden,net.emb.weight.detach())
    ce=F.cross_entropy(logits.double(),y,reduction='none')
    objs={'ce':ce}
    for j in range(3):
        u=torch.randn(m.D,generator=torch.Generator().manual_seed(572+j))
        objs['fixed'+str(j)]=(hidden*u).sum(1)
    rows=[]
    for loss,obj in objs.items():
        grads=torch.autograd.grad(obj.sum(),[src,mem]+[o for a,o in acts.values()],retain_graph=True)
        root=dict(seed=seed,step=step,objective=loss)
        for name,g in zip(['src','mem'],grads[:2]):
            energy=g.double().square().sum(-1)
            locality=float((energy[torch.arange(N),pos]/energy.sum(1).clamp_min(1e-40)).mean())
            # Coalesce occurrences to compare actual source lookup updates. Each word occurs once per sentence.
            z=g.double().flatten(1).norm(dim=1)
            cos=torch.einsum('nid,mjd,nmij->nm',g.double(),g.double(),(x[:,None,:,None]==x[None,:,None,:]).double())
            cos/= (z[:,None]*z).clamp_min(1e-45)
            s={}
            for k,mk in masks.items():
                s[k]=float(cos[mk].mean())
                s[k+'_abs']=float(cos[mk].abs().mean())
                s[k+'_neg']=float((cos[mk]<0).float().mean())
            rows.append(dict(**root,block=name,locality=locality,**s))
        for (key,(a,_)),g in zip(acts.items(),grads[2:]):
            weight_grad=g.transpose(1,2)@a
            rows.append(dict(**root,block=key,locality='',**describe(weight_grad,masks)))
    return rows

if __name__=='__main__':
    torch.set_num_threads(3)
    sets=[corpus(i) for i in range(2)]
    net=m.Model().eval()
    data=[]
    for seed,step,s in snapshots():
        net.load_state_dict(s)
        data+=measure(net,sets[int(seed>=818)],seed,step)
        if step==6000:
            print(seed,flush=True)
            if seed==817:save('discovery',data);data=[]
    save('holdout',data)

