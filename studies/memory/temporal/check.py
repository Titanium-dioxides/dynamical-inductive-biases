from readout import *
@torch.inference_mode()
def check():
    p=init(89,'cuda');w=layers(torch.randn(L,3,device='cuda'))
    x=expand(torch.as_tensor(corpus(76,1)[0,:,:,:T],device='cuda').long())
    a=train_forward(p,x,w,kernel('cuda'))[0]
    z=None;errs=[]
    for i in range(S):
        logits=advance(p,x[:,:,i,:4],w,z,read=True)
        errs.append((logits-a[:,:,i,3]).abs().max().item())
        z=advance(p,x[:,:,i],w,z)
    print('Causal parallel vs isolated sentence max difference',max(errs))
    assert max(errs)<.0001
    alt=x.clone()
    alt[:,:,:,4]=(alt[:,:,:,4]-O+1)%16+O
    b=train_forward(p,alt,w,kernel('cuda'))[0]
    assert torch.equal(a[:,:,0,3],b[:,:,0,3]) and torch.equal(a[0,:,:,3],b[0,:,:,3])
    alt=x.clone(); alt[:,:,6:,4]=(alt[:,:,6:,4]-O+1)%16+O
    c=train_forward(p,alt,w,kernel('cuda'))[0]
    assert torch.equal(c[:,:,:6],a[:,:,:6]) and torch.equal(c[:,:,6,3],a[:,:,6,3])
    print('No future value leakage. Only channel activities survive.')
    for seed in range(85101,85113):
        e,s,g,q,y=paired(seed+41612)
        assert np.array_equal(e[0,:,[2,3,0,1]].transpose(1,0,2),e[1])
        assert np.array_equal(s[0,:,:,4],s[1,:,:,4])
        assert not ((q>=O)&(q<O+K)).any()
        assert np.all(q[:,:,3]!=e[0,:,:2,3])
        assert np.array_equal(y[0],y[1,:,::-1])
    print('Paired order, lexical change, no cue values, matched object sequence verified.')
if __name__=='__main__':check()
