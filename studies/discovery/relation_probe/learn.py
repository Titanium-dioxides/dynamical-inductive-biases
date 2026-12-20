"""Rule-independent writer. The inputs are KV caches, answer sites and unlabeled queries."""
import torch
import torch.nn.functional as F
from tasks import ROOT, DynamicCache,load,dataset,TRAIN,TEST
import csv,json,sys,time

def tokenize(tok,texts):
    return torch.tensor([tok.encode(s,add_special_tokens=False).ids for s in texts])
def render(rows,tag):
    return [f'{tag}: {x} -> {y}\n' for x,y in rows]
def corrupt(rows):
    return [(rows[(i+1)%3][0],y) for i,(_,y) in enumerate(rows)]
def prefixes(t,episodes,tag):
    lines=[render(rows,tag) for rows in episodes]
    parts=[tokenize(t,r) for r in lines]
    x=torch.stack(parts).flatten(1)
    assert torch.equal(x,tokenize(t,[''.join(r) for r in lines]))
    length=x.size(1)//3
    sites=torch.tensor([length-2,2*length-2,3*length-2])
    for i,rows in enumerate(episodes):
        for j,(q,y) in enumerate(rows):
            assert t.decode([int(x[i,sites[j]])]) in (y,' '+y)
    return x,sites
def queries(t,examples,tag):
    return tokenize(t,[f'{tag}: {x} ->'+(' ' if x[0].isdigit() else '') for x in examples])
def cache(net,x):
    return list(net.model(input_ids=x,use_cache=True).past_key_values)
def signal(mem,sites):
    return torch.stack([v[:,:,sites].float().mean(2) for _,v in mem],dim=1)
def features(a,b,ca,cb):
    # Difference of means plus difference of counterfactual pairing effects.
    return torch.stack((a-b,(a-ca)-(b-cb)),dim=1)
def writer(features,gates):
    return (features*gates[None,:,:,:,None]).sum(1)
def predict(net,mem,sites,questions,delta=None):
    state=DynamicCache()
    for i,(k,v) in enumerate(mem):
        if delta is not None:
            new=v.clone()
            new[:,:,sites]=(v[:,:,sites].float()+delta[:,i,:,None,:]).to(v.dtype)
            v=new
        state.update(k,v,i)
    return net(input_ids=questions,use_cache=True,past_key_values=state,logits_to_keep=1).logits[:,0].float()
def prep(net,t,rows,tags=('Input','Example'),same=False):
    a=[r['a'] for r in rows]
    b=[r['b'] for r in rows] if not same else [x[1:]+x[:1] for x in a]
    ac,bc=map(lambda batch:list(map(corrupt,batch)),(a,b))
    x,sites=prefixes(t,a,tags[0])
    y,sy=prefixes(t,b,tags[1])
    assert torch.equal(sites,sy)
    ap,_=prefixes(t,ac,tags[0])
    bp,_=prefixes(t,bc,tags[1])
    assert torch.equal(x[:,sites],ap[:,sites]) and torch.equal(y[:,sites],bp[:,sites])
    with torch.no_grad():
        am=cache(net,x)
        bm=cache(net,y)
        av,bv=signal(am,sites),signal(bm,sites)
        aa=signal(cache(net,ap),sites)
        bb=signal(cache(net,bp),sites)
    return am,bm,sites,features(av,bv,aa,bb),(aa,bb)

def fit(net,t):
    net.requires_grad_(False)
    g=torch.nn.Parameter(torch.stack([torch.ones(28,8),torch.zeros(28,8)]))
    opt=torch.optim.Adam([g],lr=0.115)
    log=[]
    for epoch in range(4):
        for j,task in enumerate(TRAIN):
            rows=dataset(task,12,53300+epoch*10+j)
            for r in rows[::2]:
                r['a'],r['b']=r['b'],r['a']
            am,bm,sites,feat,_=prep(net,t,rows)
            for qi in range(2):
                inputs=[r['queries'][qi][0] for r in rows]
                with torch.no_grad():
                    pred=predict(net,am,sites,queries(t,inputs,'Input'))
                    target=(pred/1.25).softmax(-1)
                opt.zero_grad()
                out=predict(net,bm,sites,queries(t,inputs,'Example'),writer(feat,g))
                loss=F.kl_div((out/1.25).log_softmax(-1),target,reduction='batchmean')*1.25**2
                obj=loss+0.01*g.square().mean()
                obj.backward()
                assert torch.isfinite(g.grad).all()
                opt.step()
                log.append([len(log),task,float(loss.detach()),float(g.grad.norm())])
                print(log[-1],flush=True)
            del am,bm
    torch.save(g.detach(),ROOT/'gates.pt')
    (ROOT/'train.json').write_text(json.dumps(log,indent=2))

if __name__=='__main__':
    fit(*load())
