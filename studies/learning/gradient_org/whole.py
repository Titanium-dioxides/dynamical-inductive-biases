"""Whole-model parameter gradients. Tied embeddings accumulate all three contributions."""
from measure import *
from torch.nn.utils import parameters_to_vector
def test(net,probe,seed,step):
    x,inp,idx,y,pos,masks=probe
    # Two of the four contexts per name and role, selected before computing gradients.
    keep=(torch.arange(len(idx))%4)<2
    masks={k:v[keep][:,keep] for k,v in masks.items()}
    x,inp,idx,y=[t[keep] for t in (x,inp,idx,y)]
    grads=[]
    for i in range(len(y)):
        scores=net(x[i:i+1],inp[i:i+1,:idx[i]+1])[0,-1]
        loss=F.cross_entropy(scores[None].double(),y[i:i+1])
        # Normalize each row before storing it, but keep all parameter blocks in proportion.
        g=parameters_to_vector(torch.autograd.grad(loss,list(net.parameters())))
        assert g.norm()>0
        grads.append(g/g.norm())
    a=torch.stack(grads)
    e=net.emb.weight.numel()
    assert list(net.parameters())[0] is net.emb.weight
    out=[]
    for label,w in [('whole',a),('tied',a[:,:e]),('internal',a[:,e:])]:
        z=F.normalize(w)@F.normalize(w).T
        row=dict(seed=seed,step=step,block=label)
        for name,mask in masks.items():
            assert mask.any()
            row[name]=z[mask].mean().item()
            row[name+'_abs']=z[mask].abs().mean().item()
        out.append(row)
    return out
if __name__=='__main__':
    torch.set_num_threads(1)
    net=m.Model().eval()
    data=[]
    probe=corpus(1)
    for seed,step,state in snapshots():
        if seed<818:continue
        net.load_state_dict(state)
        data+=test(net,probe,seed,step)
    save('whole',data)
    for b in ['whole','tied','internal']:
        for s in (0,1000,3000,6000):
            print(b,s,np.array([[r[k] for k in list(r)[3:]] for r in data if r['block']==b and r['step']==s]).mean(0).round(3))
