"""Precompute rule vectors with no access to the test query or its answer."""
from base import load,save,ROOT,DynamicCache
from itertools import permutations,product
import torch
import torch.nn.functional as F
import sys

RULES=(-1,0,1)
def line(x,y=None,fmt='Input: {} -> '):
    return fmt.format(x)+('' if y is None else str(y)+'\n')
def prompt(order,r,fmt='Input: {} -> '):
    return ''.join(line(x,x+r,fmt) for x in order)
def tokens(t,texts):
    return torch.tensor([t.encode(s,add_special_tokens=False).ids for s in texts])
def bank(net,t,examples,anchor,fmt='Input: {} -> '):
    # Average over all six example orders. The same probe is presented for all rules.
    orders=list(permutations(examples))
    strings=[prompt(order,r,fmt)+line(anchor,fmt=fmt) for r in RULES for order in orders]
    x=tokens(t,strings)
    assert x.size(1)==30 and (x[:,24:]==x[0,24:]).all()
    out=net.model(input_ids=x,output_hidden_states=True,use_cache=True)
    # [source rule, order, number of demos so far, layer input, width].
    h=torch.stack([z[:,5::8].float() for z in out.hidden_states[:-1]],dim=2).unflatten(0,(3,6))
    assert h.shape==(3,6,4,28,1024)
    assert torch.equal(h[0,:,0],h[2,:,0])
    return h,out.past_key_values

def centered(h):
    a=h.mean(1)
    return a-a.mean(0,keepdim=True)

class Test:
    def __init__(self,net,t,orders,queries,fmt='Example: {} -> ',blank=False):
        self.net=net
        self.t=t
        # Source and target are crossed for each order. Query is never part of a donor.
        cases=list(product(orders,permutations(range(3),2),queries))
        prefix=[prompt(o,RULES[r],fmt) if not blank else '' for o,(r,d),q in cases]
        suffix=[line(q,fmt=fmt) for o,(r,d),q in cases]
        self.p=tokens(t,prefix)
        self.x=tokens(t,suffix)
        assert torch.equal(tokens(t,[a+b for a,b in zip(prefix,suffix)]),torch.cat([self.p,self.x],1))
        self.r,self.d,self.q=torch.tensor([[r,d,q] for o,(r,d),q in cases]).T
        self.order=[''.join(map(str,o)) for o,_,_ in cases]
        self.digits=tokens(t,[str(i) for i in range(10)]).flatten()
        assert len(self.digits)==10
        self.dest=self.digits[self.q+self.d-1]
        self.orig=self.digits[self.q+self.r-1]
        self.idx=torch.arange(len(self.q))
        self.cache=[]
        if not blank:
            z,inv=self.p.unique(dim=0,return_inverse=True)
            for k,v in net.model(input_ids=z,use_cache=True).past_key_values:
                self.cache.append((k[inv],v[inv]))
        self.rows=[]

    def run(self,name,layer=-1,delta=None,mutate=None,attach=None,site=-1):
        cache=DynamicCache()
        for i,(k,v) in enumerate(self.cache):
            if mutate is not None:
                k,v=mutate(i,k,v)
            cache.update(k,v,i)
        handles=[]
        if delta is not None:
            def inject(_,args):
                h=args[0].clone()
                h[:,site]=(h[:,site].float()+delta).to(h.dtype)
                return (h,)+args[1:]
            handles.append(self.net.model.layers[layer].register_forward_pre_hook(inject))
        if attach is not None:
            attach(handles)
        try:
            out=self.net(input_ids=self.x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        finally:
            for hook in handles:hook.remove()
        logits=out.logits[:,0].float()
        pred=logits.argmax(1)
        z=logits[self.idx,self.dest]-logits[self.idx,self.orig]
        for i in self.idx.tolist():
            self.rows.append(dict(mode=name,order=self.order[i],old=int(self.r[i])-1,new=int(self.d[i])-1,
                x=int(self.q[i]),pred=self.t.decode([int(pred[i])]),hit=int(pred[i]==self.dest[i]),
                kept=int(pred[i]==self.orig[i]),margin=float(z[i])))
        print(name,'n, hit, kept, margin',len(pred),int((pred==self.dest).sum()),int((pred==self.orig).sum()),round(float(z.mean()),3),flush=True)
        return logits

def kv_delta(test,cache,which='kv',start=0,end=28,sites=None):
    def mutate(i,k,v):
        if not start<=i<end:return k,v
        def change(x,src,kind):
            if kind not in which:return x
            z=src[:,:,:24].float().unflatten(0,(3,6)).mean(1)
            delta=z[test.d]-z[test.r]
            if sites is not None:
                mask=torch.zeros(24)
                mask[sites]=1
                delta*=mask[None,None,:,None]
            return (x.float()+delta).to(x.dtype)
        return change(k,cache[i][0],'k'),change(v,cache[i][1],'v')
    return mutate

@torch.inference_mode()
def search(net,t):
    h,cache=bank(net,t,[2,4,6],8)
    a=centered(h)[:,3]
    test=Test(net,t,[(4,6,2),(6,2,4)],[1,3,5])
    test.run('base')
    for kind in ['kv','k','v']:
        test.run('prefix_'+kind,mutate=kv_delta(test,cache,kind))
    for layer in range(2,28,2):
        for typ in ('replace','add'):
            delta=a[test.d,layer]
            if typ=='replace':delta=delta-a[test.r,layer]
            test.run(typ+str(layer),layer,delta)
        save('scan',test.rows)
if __name__=='__main__':
    search(*load())
