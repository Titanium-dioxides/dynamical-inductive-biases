"""Out-of-digit test. Layers use zero-based indices. No fitting on test queries."""
from shift import *
from base import ROOT
import itertools

def partitions(reverse):
    if not reverse:
        return (1,2,3),4,(4,5,6),(7,8)
    return (6,7,8),5,(3,4,5),(1,2)

def matched(net,t,examples,anchor):
    # The three rule conditions have identical outputs; inputs vary instead.
    x=tokens(t,[prompt(tuple(a-r for a in o),r)+line(anchor)
                for r in RULES for o in permutations(examples)])
    assert ((x.view(3,6,30)[:,:,6:24:8]-x.view(3,6,30)[:1,:,6:24:8])==0).all()
    out=net.model(input_ids=x,output_hidden_states=True,use_cache=True)
    h=torch.stack([z[:,5::8].float() for z in out.hidden_states[:-1]],dim=2).unflatten(0,(3,6))
    return h,out.past_key_values

def check_data(a,anchor,o,q):
    seen={v+r for v in a for r in RULES}|{anchor}
    heldout={x+r for x in q for r in RULES}
    assert not seen&heldout and not set(q)&set(o) and not set(o)&set(a)

@torch.inference_mode()
def main(net,t):
    results=[]
    vectors={}
    for rev in (False,True):
        a,anchor,o,q=partitions(rev)
        check_data(a,anchor,o,q)
        h,cache=bank(net,t,a,anchor)
        hm,cm=matched(net,t,a,anchor)
        z=centered(h)[:,3,20]
        zm=centered(hm)[:,3,20]
        vectors['high' if rev else 'low']=dict(fixed_input=z,fixed_output=zm)
        test=Test(net,t,list(permutations(o)),q)
        # Test cached inference on representative example.
        base=test.run('base')
        direct=net(input_ids=torch.cat([test.p[:6],test.x[:6]],1),use_cache=False,logits_to_keep=1).logits[:,0]
        print('cache check',float((direct.float()-base[:6]).abs().max()),flush=True)
        assert (base[:6].argmax(1)==direct.argmax(1)).all()
        for typ in ('v','k','kv'):
            test.run('prefix_'+typ,mutate=kv_delta(test,cache,typ))
        test.run('fixed_output_v',mutate=kv_delta(test,cm,'v'))
        for name,u in [('vector',z),('fixed_output_vector',zm)]:
            delta=u[test.d]-u[test.r]
            test.run(name,20,delta)
        test.run('vector_add',20,z[test.d])
        test.run('vector_random',20,(z[test.d]-z[test.r])[:,torch.randperm(1024,generator=torch.Generator().manual_seed(927))])
        test.run('vector_wrong_site',20,z[test.d]-z[test.r],site=-2)
        # A separate donor-independent baseline: no recipient examples.
        blank=Test(net,t,[o],q,blank=True)
        blank.run('blank')
        blank.run('blank_add',20,z[blank.d])
        for row in test.rows+blank.rows:
            row['donor']='high' if rev else 'low'
        results.extend(test.rows+blank.rows)
        save('validation',results)
    torch.save(vectors,ROOT/'directions.pt')

if __name__=='__main__':
    main(*load())
