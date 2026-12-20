from evaluate import *
@torch.inference_mode()
def test():
    x=expand(torch.as_tensor(corpus(997,1)[0,:,:,:T],device='cuda').long().reshape(-1,T)).reshape(M,B,S,T)
    p=init(1000,'cuda')
    w=layers(torch.zeros(L,3,device='cuda'))
    orig=train_forward(p,x,w,kernel('cuda'))[0]
    r=None
    err=[]
    for j in range(S):
        y=advance(p,x[:,:,j,:3],w,r,read=True)
        err.append((orig[:,:,j,2]-y).abs().max().item())
        r=advance(p,x[:,:,j],w,r)
    print('Max FP32 difference',max(err))
    assert max(err)<1e-4
    c=x.clone()
    for j in [0,47,94]:
        c.copy_(x)
        c[:,:,j:,3]=(c[:,:,j:,3]-O+1)%16+O
        alt=train_forward(p,c,w,kernel('cuda'))[0]
        assert torch.equal(alt[:,:,:j],orig[:,:,:j])
        assert torch.equal(alt[:,:,j,2],orig[:,:,j,2])
    before=r.clone()
    advance(p,x[:,:,0,:3],w,r,read=True)
    assert torch.equal(r,before)
    for seed in SEEDS:trials(seed)
    print('No answer or future leakage in these tests. Probes do not mutate state.')
    s,k,lag,old=natural(SEEDS[0])
    for c in range(3):
        ix=(k==c)&(old>=0)
        print(KINDS[c],ix.sum(),(s[:,:,3][ix]!=old[ix]).mean())
test()
