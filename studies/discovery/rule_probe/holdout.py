"""New contexts, frozen projector. No test query during code extraction."""
from blind import *
from collections import Counter
SOURCE='Item: {} -> '
TARGET='Value: {} = '

def get_cache(net,t,texts):
    x=tokens(t,texts)
    assert x.shape[1]==24
    compact,inv=x.unique(dim=0,return_inverse=True)
    return [(k[inv],v[inv]) for k,v in net.model(input_ids=compact,use_cache=True).past_key_values]

def edited(cache,delta=None):
    state=DynamicCache()
    for i,(k,v) in enumerate(cache):
        if delta is not None:k,v=broadcast(delta)(i,k,v)
        state.update(k,v,i)
    return state

def infer(net,t,state,questions):
    x=tokens(t,questions)
    top=net(input_ids=x,past_key_values=state,use_cache=True,logits_to_keep=1).logits[:,0].argmax(1)
    return [t.decode([int(token)]) for token in top]

@torch.inference_mode()
def main(net,t):
    p=torch.load(ROOT/'projector.pt',weights_only=True)
    rows=[]
    for low in (True,False):
        a,o,q=((2,3,4),(3,4,5),(6,7)) if low else ((5,6,7),(4,5,6),(2,3))
        orders=list(zip(permutations(a),list(permutations(o))[::-1]))
        cases=list(product(orders,range(-2,3),RULES))
        source=[prompt(seq,r,SOURCE) for (seq,_),r,_ in cases]
        rec=[prompt(seq,r,TARGET) for (_,seq),_,r in cases]
        sc=get_cache(net,t,source)
        rc=get_cache(net,t,rec)
        scode=encode(read_v(sc),p)
        rcode=encode(read_v(rc),p)
        d=decode(scode-rcode,p)
        # These arrays are complete before creating test questions.
        for x in q:
            assert x not in a and x not in o
            sq=[line(x,fmt=SOURCE)]*len(cases)
            rq=[line(x,fmt=TARGET)]*len(cases)
            for texts,suffix in [(source,sq),(rec,rq)]:
                assert torch.equal(tokens(t,[s+u for s,u in zip(texts,suffix)]),
                                   torch.cat([tokens(t,texts),tokens(t,suffix)],1))
            direct=infer(net,t,edited(sc),sq)
            raw=infer(net,t,edited(rc),rq)
            swap=infer(net,t,edited(rc,d),rq)
            gain=infer(net,t,edited(rc,1.5*d),rq)
            for i,((s,b),new,old) in enumerate(cases):
                split='extra' if abs(new)==2 else 'same' if new==old else 'switch'
                rows.append(dict(split=split,source=''.join(map(str,s)),recipient=''.join(map(str,b)),
                       new=new,old=old,x=x,target=x+new,original=x+old,direct=direct[i],base=raw[i],
                       swap=swap[i],gain=gain[i],code0=float(scode[i,0]),code1=float(scode[i,1]),
                       old0=float(rcode[i,0]),old1=float(rcode[i,1])))
            save('holdout',rows)
            print(low,x,flush=True)
    for group in ('switch','same','extra'):
        z=[r for r in rows if r['split']==group]
        print(group,len(z),{k:sum(r[k]==str(r['target']) for r in z) for k in ('direct','base','swap','gain')})
if __name__=='__main__':
    main(*load())
