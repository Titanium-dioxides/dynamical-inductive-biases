"""Compress to a rule-specific signature at one demonstration answer position."""
from validate import *
def values(cache):
    # [rule, demo, layer, KV head, width]. Same target digit in each paired source.
    v=torch.stack([z[:,:,6:24:8].float().transpose(1,2) for k,z in cache],dim=2)
    v=v.unflatten(0,(3,6)).mean(1)
    return v-v.mean(0,keepdim=True)

def write_rule(target,signature,source=None,layers=range(28),demos=(0,1,2),heads=None):
    # target is the requested rule index. Source is optional. No test query passed in.
    def mutate(i,k,v):
        if i not in layers:return k,v
        d=signature[target,:,i]
        if source is not None:d=d-signature[source,:,i]
        out=v.clone()
        if heads is not None:
            mask=torch.zeros(8)
            mask[heads]=1
            d=d*mask[None,None,:,None]
        for j in demos:
            out[:,:,8*j+6]=(out[:,:,8*j+6].float()+d[:,j]).to(out.dtype)
        return k,out
    return mutate

@torch.inference_mode()
def study(net,t):
    results=[]
    signatures={}
    for rev in (False,True):
        a,anchor,o,q=partitions(rev)
        check_data(a,anchor,o,q)
        _,cache=matched(net,t,a,anchor)
        sig=values(cache)
        side='high' if rev else 'low'
        signatures[side]=sig
        test=Test(net,t,list(permutations(o)),q,fmt='Case: {} => ')
        test.run('base')
        test.run('all_v',mutate=kv_delta(test,cache,'v'))
        test.run('no_answers',mutate=kv_delta(test,cache,'v',sites=[i for i in range(24) if i%8!=6]))
        def trial(name,u=sig,known=True,**kw):
            test.run(name,mutate=write_rule(test.d,u,test.r if known else None,**kw))
        trial('answers')
        trial('window',layers=range(16,20))
        trial('omit_window',layers=set(range(28))-set(range(16,20)))
        for j in range(3):
            trial('from'+str(j+1),sig[:,j:j+1].expand_as(sig))
            trial('to'+str(j+1),demos=[j])
        mean=sig.mean(1,keepdim=True).expand_as(sig)
        trial('mean',mean)
        trial('blind',mean,False)
        trial('blind2',2*mean,False)
        trial('wrong',mean.roll(1,dims=0),False)
        trial('blind2_random',2*mean.flip(-1),False)
        trial('blind2_window',2*mean,False,layers=range(16,20))
        for row in test.rows:row['donor']=side
        results.extend(test.rows)
        save('compress',results)
        torch.save(signatures,ROOT/'signatures.pt')
if __name__=='__main__':
    study(*load())
