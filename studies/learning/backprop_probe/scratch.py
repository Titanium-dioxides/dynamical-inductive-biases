"""Paired from-scratch COGS training. Do not mix smaller and full networks in this process."""
from balance import *
import time,copy
F=torch.nn.functional
m.D=48
m.FF=96
torch.set_num_threads(3)

def ids(split):
    return np.array([i for i,(a,b) in enumerate(m.dataset(split)) if len(a)<=8 and len(b)<=49])
def sample(split,indices):
    x,b=m.padded(split,indices,8,48,'cpu')
    return x,b[:,:-1],b[:,1:]
def ce(p,y):
    return F.cross_entropy(p.flatten(0,1),y.reshape(-1),ignore_index=0)
@torch.no_grad()
def evalset(net,pack):
    x,inp,y=pack
    logits=torch.cat([net(a,b) for a,b in zip(x.split(32),inp.split(32))])
    hits=logits.argmax(-1)==y
    return float(ce(logits,y)),float(hits[y!=0].float().mean()),float((hits|y.eq(0)).all(1).float().mean())
def one(seed,arm,start,train,dev,gen):
    torch.manual_seed(seed)
    net=m.Model().eval() # disable dropout for exact paired updates
    if arm!='initial':change(net,{'balanced':1,'inverse':-1}[arm])
    with torch.no_grad():
        pred=net(*train[0][:2])
        err=float((pred-start).abs().max())
        assert err<1e-4
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,betas=(.9,.98),weight_decay=.01,foreach=True)
    out=[]
    for step,batch in enumerate(train,1):
        x,inp,y=batch
        opt.zero_grad(set_to_none=True)
        value=ce(net(x,inp),y)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step in [1,20,50,100,160]:
            d,da,de=evalset(net,dev)
            g,ga,ge=evalset(net,gen)
            out.append(dict(seed=seed,arm=arm,step=step,err=err,dev=d,gen=g,dev_tok=da,gen_tok=ga,dev_exact=de,gen_exact=ge))
    return out

if __name__=='__main__':
    t=time.time()
    rng=np.random.default_rng(875)
    tr=ids('train')
    dev=sample('dev',rng.choice(ids('dev'),128,False))
    gen=sample('gen',rng.choice(ids('gen'),128,False))
    print('eligible',len(tr),len(ids('dev')),len(ids('gen')),flush=True)
    data=[]
    for seed in range(1711,1719):
        stream=np.random.default_rng(seed+1200).choice(tr,(160,16))
        batches=[sample('train',indices) for indices in stream]
        torch.manual_seed(seed)
        with torch.no_grad():start=m.Model().eval()(*batches[0][:2])
        for arm in ['initial','balanced','inverse']:
            data+=one(seed,arm,start,batches,dev,gen)
            print(seed,arm,round(data[-1]['dev'],4),round(data[-1]['gen'],4),round(time.time()-t,2),flush=True)
            save('scratch',data)
