"""Real single-module edits on held-out factual probes and independent monitor text."""
from measure import *
@torch.no_grad()
def outputs(m,x,p,edit,idx,rep):
    h=m.token(x)+m.pos[:x.size(1)]
    mask=m.mask[:x.size(1),:x.size(1)]
    for i,b in enumerate(m.blocks):
        for k,f in enumerate((lambda z:b.selfatt(b.pre(z),mask),b.ff)):
            z=f(h)
            z=z.contiguous()
            u=z.view(12,-1,rep*z.size(1),256)
            j=2*i+k
            u[j].add_(u[j]@edit[j].mT)
            h=h+z
    return m.final(h[torch.arange(len(h),device=dev),p])
def get(m,x,p,y):
    b=len(y)
    g,_,_=grads(m,x[::8],y[:,:2],p[::8])
    norm2=g.square().sum(2).T
    base_edit=g.transpose(0,1).reshape(12,b,256,256)/norm2[:,:,None,None]
    pair=m.token.weight[y[:,0]]-m.token.weight[y[:,1]]
    sign=torch.tensor([1.,-1.],device=dev)[None,None,:]
    def expand(z):return z.view(b,8,*z.shape[1:])[:,None].expand(b,2,8,*z.shape[1:]).reshape(b*16,*z.shape[1:]).repeat(12,*([1]*(z.ndim-1)))
    xx,pp=expand(x),expand(p)
    with torch.no_grad():
        h=hidden(m,x)[0][torch.arange(len(x),device=dev),p].view(b,8,-1)
    d0=(h[:,:7]*pair[:,None]).sum(-1)
    ref=(h[:,7]@m.token.weight.T).log_softmax(-1)
    support=xx[::8].contiguous()
    pos=pp[::8].contiguous()
    target=.01
    eta=sign*torch.full((12,b,2),target,device=dev)
    def edits():return (base_edit[:,:,None,:,:]*eta[...,None,None]).reshape(12,b*2,256,256)
    for _ in range(6):
        q=outputs(m,support,pos,edits(),None,1).view(12,b,2,-1)
        d=((q*pair[None,:,None]).sum(-1)-d0[None,:,:1])*sign
        if (abs(d-target)<.00015).all():break
        eta=torch.where(abs(d-target)<.00012,eta,eta*(target/d.clamp_min(.00001)).clamp(.5,1.5))
    z=outputs(m,xx,pp,edits(),None,8).view(12,b,2,8,256)
    change=((z[:,:,:,:7]*pair[None,:,None,None]).sum(-1)-d0[None,:,None])*sign[...,None]
    # KL in float64 avoids cancellation for small steps.
    qlog=(z[:,:,:,7]@m.token.weight.T).double().log_softmax(-1)
    base=(h[:,7]@m.token.weight.T).double().log_softmax(-1)[None,:,None]
    kl=(base.exp()*(base-qlog)).sum(-1)
    drift=(base-qlog).gather(-1,y[None,:,None,2,None].expand(12,b,2,1)).squeeze(-1)
    return torch.cat([change,kl[...,None],drift[...,None]],-1).cpu().numpy()

def main():
    tm=time.time()
    x,p,y=data()
    # Use 32 distinct natural passages as retention anchors instead of the common template.
    aux=stream('monitor',39177,32)
    xs=[]
    for i in range(len(x)):
        xs.append(x[i,:p[i].item()+1].tolist() if i%8!=7 else aux[i//8,:32].tolist())
    x,p=pad(xs);y[:,2]=aux[:,32]
    m=CausalLM().to(dev).eval().requires_grad_(False)
    for seed in range(10201,10209):
        dest=f'functional_{seed}.npz'
        results=[]
        for t in steps:
            m.load_state_dict(torch.load(f'states/{seed}_{t}.pt',map_location=dev,weights_only=True))
            q=np.concatenate([get(m,x[a*8:(a+8)*8],p[a*8:(a+8)*8],y[a:a+8]) for a in range(0,32,8)],1)
            assert np.isfinite(q).all()
            results.append(q)
        obs=np.stack(results)
        np.savez_compressed(dest,obs=obs,code=digest('effects.py'))
        print(seed,round(time.time()-tm,2),np.mean(abs(obs[...,0]-.01)<.0005),flush=True)
    print('complete edits')
if __name__=='__main__':main()
