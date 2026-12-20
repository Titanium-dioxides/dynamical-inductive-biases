"""Read-only phase and visit-count tests. Labels only used to fit the regression."""
from diagnose import *
@torch.no_grad()
def probe(p,w):
    # 768 distinct IID scenes per seed, fixed prompt regardless of the actors or topic.
    x=stack([streams(s+514555,256)[:,0].reshape(-1,S,5) for s in SEEDS])
    q=ts([0,1,17]).expand(M,x.shape[1],-1)
    timeidx=torch.arange(S,device=device).expand(M,x.shape[1],-1)
    mark=((x[:,:,:,2]-R)//2==0).long()
    y=torch.stack((timeidx,mark.cumsum(-1)-mark),-1)%16
    state=None;features=[]
    for i in range(S):
        z=advance(p,q,w,state,read=True)
        features.append(z)
        state=advance(p,x[:,:,i,:4],w,state)
    x=torch.stack(features,2).double()
    def flat(a):return a.flatten(1,2)
    # Fixed linear ridge with centered intercept. Match train/test lengths and compare extrapolation.
    xtr=flat(x[:,:512,16:48])
    mu=xtr.mean(1,keepdim=True)
    xtr=xtr-mu
    ytr=F.one_hot(flat(y[:,:512,16:48]),16).flatten(-2).double()
    bias=ytr.mean(1,keepdim=True)
    gram=xtr.transpose(1,2)@xtr
    reg=gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-6)*.001
    weight=torch.linalg.solve(gram+torch.eye(V,device=device)*reg[:,None,None],xtr.transpose(1,2)@(ytr-bias))
    pred=((x[:,512:]-mu[:,None])@weight[:,None]+bias[:,None]).reshape(M,256,S,2,16).argmax(-1)
    return pred.cpu().numpy().astype(np.int8),y[:,512:].cpu().numpy().astype(np.int8)
if __name__=='__main__':
    for age in [0,12288,36864,49152]:
        while not (root/f'net_{D}_{age}.npz').exists():time.sleep(4)
        p,w,digest=load(age)
        pred,y=probe(p,w)
        np.savez_compressed(root/f'probe_{D}_{age}.npz',pred=pred,target=y,digest=digest)
        print(D,age,((pred==y)[:,:,16:48]).mean((1,2)).reshape(-1,3,2).mean(0),flush=True)
    print("complete",D,flush=True)
