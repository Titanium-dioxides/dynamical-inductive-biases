"""Blind interchange of a two-dimensional rule subspace. No arithmetic labels at transfer."""
from compress import *
def read_v(cache):
    return torch.stack([v[:,:,6:24:8].float().transpose(1,2) for k,v in cache],dim=2)
def calibrate(net,t):
    # Six output-balanced contexts per rule, using only digits 3,4,5,6.
    orders=[o for o in product((4,5),repeat=3) if len(set(o))>1]
    texts=[prompt([y-r for y in o],r,'Train: {} -> ') for r in RULES for o in orders]
    codes=tokens(t,texts)
    assert codes.size(1)==24
    v=read_v(net.model(input_ids=codes,use_cache=True).past_key_values)
    means=v.mean(1).unflatten(0,(3,len(orders))).mean(1)
    # Normalize layer scales before constructing the global subspace.
    scale=means.flatten(1).view(3,28,-1).norm(dim=2).mean(0).view(1,28,1,1)
    c=(means-means.mean(0,keepdim=True))/scale
    basis=torch.linalg.qr(c[:2].flatten(1).T).Q.T.contiguous()
    assert torch.allclose(basis@basis.T,torch.eye(2),atol=1e-5)
    return dict(scale=scale,basis=basis)

def encode(v,projector):
    return (v.mean(1)/projector['scale']).flatten(1)@projector['basis'].T

def decode(code,projector):
    return (code@projector['basis']).view(-1,28,8,128)*projector['scale']

def transfer(source,recipient,projector):
    # No access to the rule index, query, answer, or any prompt text.
    return decode(encode(source,projector)-encode(recipient,projector),projector)

def broadcast(delta,layers=range(28),heads=range(8)):
    def edit(i,k,v):
        if i not in layers:return k,v
        out=v.clone()
        for j in (6,14,22):
            out[:,heads,j]=(out[:,heads,j].float()+delta[:,i,heads]).to(out.dtype)
        return k,out
    return edit

def build(net,t,rev):
    a,anchor,o,q=partitions(rev)
    check_data(a,anchor,o,q)
    orders=list(permutations(o))
    test=Test(net,t,orders,q,fmt='Case: {} => ')
    # Construct six source permutations independently of the query and of the target label.
    donor_orders=list(permutations(a))
    source_text=[prompt(seq,r) for seq in donor_orders for r in RULES]
    src=tokens(t,source_text)
    arr=read_v(net.model(input_ids=src,use_cache=True).past_key_values)
    links=torch.arange(6).repeat_interleave(12)
    donor=arr[links*3+test.d]
    old=read_v(test.cache)
    for group in (old,donor):
        assert torch.equal(group[::2],group[1::2])
    return test,donor,old

@torch.inference_mode()
def main(net,t):
    p=calibrate(net,t)
    torch.save(p,ROOT/'projector.pt')
    results=[]
    for rev in (False,True):
        test,src,old=build(net,t,rev)
        def run(mode,delta,**kw):
            test.run(mode,mutate=broadcast(delta,**kw))
        d=transfer(src,old,p)
        assert torch.equal(d[::2],d[1::2])
        test.run('base')
        run('blind',d)
        run('blind_1.5',1.5*d)
        run('window',d,layers=range(16,20))
        run('omit_window',d,layers=set(range(28))-set(range(16,20)))
        run('permuted',d.flip(-1))
        raw=src.mean(1)-old.mean(1)
        run('raw',raw)
        run('orthogonal',raw-d)
        for j in range(3):
            run('after'+str(j+1),transfer(src[:,j:j+1],old,p))
        for row in test.rows:row['donor']='high' if rev else 'low'
        results.extend(test.rows)
        save('blind',results)
    print('done')
if __name__=='__main__':
    main(*load())
