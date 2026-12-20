"""Local output-coordinate Jacobians in a common residual basis."""
from lm import *
from pathlib import Path
torch.backends.cuda.matmul.allow_tf32=False
dev='cuda'
steps=[0,16,64,128,256,512,1024,1536,2048]
def read(p):return json.loads(Path(p).read_text())
def paired_scale(m):
    # Exact power-of-two gauge changes of Q/K, V/O and the affine FFN input.
    with torch.no_grad():
        for j,b in enumerate(m.blocks):
            a=b.selfatt;d=a.qkv.weight.shape[1]
            def scale(shift):return torch.exp2(((torch.arange(d,device=dev)+j+shift)%7-3).float())
            q,v,f=scale(0),scale(2),scale(4)
            s=torch.cat([q,1/q,v])
            a.qkv.weight.mul_(s[:,None]);a.qkv.bias.mul_(s)
            a.o.weight.div_(v[None,:])
            b.ff[0].weight.mul_(f);b.ff[0].bias.mul_(f)
            b.ff[1].weight.div_(f[None,:])

def pad(xs):
    n=max(map(len,xs))
    return torch.tensor([x+[0]*(n-len(x)) for x in xs],device=dev),torch.tensor([len(x)-1 for x in xs],device=dev)
def data():
    rows=read('probe_W.json')
    seq=[];ys=[]
    for i,r in enumerate(rows):
        k=i%4;x=r['x']
        seq.extend([x[k][0],*x[k][1:],*x[k^2][1:],*x[k^1][1:],r['anchor'][:-1]])
        ys.append([*r['y'],r['anchor'][-1]])
    x,p=pad(seq)
    return x,p,torch.tensor(ys,device=dev)

def stream(name,seed,n=128):
    seq=np.load(name+'.npy')
    a=np.random.default_rng(seed).choice(len(seq)//33,n,replace=False)*33
    return torch.tensor(seq[a[:,None]+np.arange(33)],device=dev,dtype=torch.long)

def hidden(m,x,bases=None):
    h=m.token(x)+m.pos[:x.size(1)]
    if torch.is_grad_enabled():h=h.detach().requires_grad_()
    mask=m.mask[:x.size(1),:x.size(1)]
    ws=[]
    for b in m.blocks:
        for f in (lambda z:b.selfatt(b.pre(z),mask),b.ff):
            w=f(h)
            if bases is not None:
                c=bases[len(ws)]
                w=w+w@c.mT
            ws.append(w)
            h=h+w
    return m.final(h),ws

def grads(m,x,y,p=None,raw=False):
    h,w=hidden(m,x)
    if p is None:
        z=h[:,-1]@m.token.weight.T
        loss=F.cross_entropy(z,y,reduction='sum')
    else:
        z=h[torch.arange(len(x),device=dev),p]
        loss=(z*(m.token.weight[y[:,0]]-m.token.weight[y[:,1]])).sum()
    gs=torch.autograd.grad(loss,w,retain_graph=raw)
    if raw:
        weights=[v for b in m.blocks for v in b.parameters()]
        n=torch.stack([v.square().sum() for v in torch.autograd.grad(loss,weights)]).reshape(len(m.blocks),12).reshape(-1,6).sum(1)
        n=n/n.sum()
    # dL/dB_j = sum over positions of dL/dw_j times w_j^T.
    out=torch.stack([g.mT@u.detach() for g,u in zip(gs,w)],1).flatten(2)
    return out,z.detach(),n.detach() if raw else None

def nat(m,seq):
    cs=[];weights=[]
    for u in seq.split(16):
        a,_,_=grads(m,u[:,:-1],u[:,-1])
        mag=a.square().sum(2)
        v=F.normalize(a,dim=-1)
        cs.append(v@v.mT);weights.append(mag/mag.sum(1,keepdim=True))
    return torch.cat(cs).cpu().numpy(),torch.cat(weights).cpu().numpy()

def facts(m):
    x,p,y=data()
    vals=[]
    for a in range(0,32,4):
        sl=slice(a*8,(a+4)*8)
        b,_,_=grads(m,x[sl],y[a:a+4,:2].repeat_interleave(8,0),p[sl])
        b=b.reshape(4,8,12,-1)
        v=F.normalize(b,dim=-1)
        cos=(v[:,0:1]*v[:,1:7]).sum(-1)
        one=(b[:,0:1]*b[:,1:7]).sum(-1)/b[:,0:1].square().sum(-1).clamp_min(1.e-20)
        vals.append(torch.stack([cos,one],-1))
    return torch.cat(vals).cpu().numpy()

def invariant(m,seq,full):
    z=seq[:8]
    for p in m.blocks.parameters():p.requires_grad_(True)
    def probe():
        a,h,g=grads(m,z[:,:32],z[:,-1],raw=True)
        u=F.normalize(a,dim=-1)
        return h,a,u@u.mT,g
    h,a,c,g=probe()
    if full:
        assert (m(z[:,:32])[:,-1]-h).abs().max()<1.e-4
        b=torch.zeros(12,256,256,device=dev,requires_grad=True)
        logits=hidden(m,z[:,:32],b)[0][:,-1]@m.token.weight.T
        actual=torch.autograd.grad(F.cross_entropy(logits,z[:,-1],reduction='sum'),b)[0].flatten(1)
        assert (actual-a.sum(0)).norm()/actual.norm()<2.e-5
    paired_scale(m)
    hh,aa,cc,gg=probe()
    m.requires_grad_(False)
    errors=[float((h-hh).abs().max()),float((a-aa).norm()/a.norm()),float((c-cc).abs().max()),float((g-gg).abs().sum()/2)]
    assert max(errors[:3])<1.e-4,errors
    return errors

def main():
    seq=stream('train',39001,128)
    hold=stream('monitor',39002,128)
    m=CausalLM().to(dev).eval().requires_grad_(False)
    start=time.time()
    for seed in range(10201,10209):
        dest=Path(f'measure_{seed}.npz')
        if dest.exists():
            assert str(np.load(dest)['code'])==digest('measure.py')
            continue
        out=[]
        for t in steps:
            m.load_state_dict(torch.load(f'states/{seed}_{t}.pt',map_location=dev,weights_only=True))
            native,wt=nat(m,seq)
            val,wtval=nat(m,hold)
            f=facts(m)
            e=invariant(m,seq,seed==10201)
            out.append((native,wt,val,wtval,f,e))
        np.savez_compressed(dest,**dict(zip(['graph','weight','monitor','weight_val','facts','invariance'],map(np.stack,zip(*out)))),code=digest('measure.py'))
        print(seed,round(time.time()-start,2),e,flush=True)
    print('complete discovery')
if __name__=='__main__':main()
