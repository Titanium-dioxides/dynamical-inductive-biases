"""Persistently tie channel geometry during training. QR keeps the two row frames orthonormal."""
from scratch import *
from torch import nn
class CoupledAttention(nn.Module):
    def __init__(self,att,tied):
        super().__init__()
        self.tied=tied
        self.d=m.D//m.H
        def augmented(proj):
            return torch.cat([proj.weight,proj.bias[:,None]],dim=1)
        with torch.no_grad():
            raw=torch.stack([augmented(att.q),augmented(att.k),augmented(att.v),F.pad(att.o.weight.T,(0,1))])
            raw=raw.reshape(2,2,m.H,self.d,m.D+1).double()
            gram=raw@raw.mT
            assert (gram[:,0]-gram[:,1]).abs().max()<1e-5
            root=torch.linalg.cholesky(gram)
            self.L=nn.Parameter((root[:,:1] if tied else root).contiguous().float())
            self.frame=nn.Parameter(torch.linalg.solve_triangular(root,raw,upper=False).float())
            self.out_bias=nn.Parameter(att.o.bias.clone())
            mask=torch.ones(2,2,1,1,m.D+1)
            mask[1,1,:,:,-1]=0
            self.register_buffer('mask',mask)
    def weights(self):
        q,r=torch.linalg.qr((self.frame*self.mask).mT,mode='reduced')
        signs=torch.sign(r.diagonal(dim1=-2,dim2=-1)).unsqueeze(-1).detach()
        w=self.L@(signs*q.mT)
        return w.reshape(4,m.D,m.D+1)
    def forward(self,h,memory,mask=None,causal=False,block=False,trace=None,swap=False):
        assert not block and trace is None and not swap
        q,k,v,o=self.weights()
        def project(x,z):
            return F.linear(x,z[:,:-1],z[:,-1]).unflatten(-1,(m.H,self.d)).transpose(1,2)
        y=F.scaled_dot_product_attention(project(h,q),project(memory,k),project(memory,v),attn_mask=mask,is_causal=causal)
        return F.linear(y.transpose(1,2).flatten(2),o[:,:-1].T,self.out_bias)

def convert(net,tied):
    change(net)
    for block in BLOCKS:
        key,name=block.rsplit('.',1)
        setattr(net.get_submodule(key),name,CoupledAttention(net.get_submodule(block),tied))
    return net

@torch.no_grad()
def check(net):
    gaps=[]
    for b in BLOCKS:
        t=net.get_submodule(b)
        w=t.weights().reshape(2,2,m.H,t.d,m.D+1)
        g=w@w.mT
        gaps.append(float((g[:,0]-g[:,1]).norm()/g[:,0].norm()))
    return np.mean(gaps)

if __name__=='__main__':
    rng=np.random.default_rng(875)
    tr=ids('train')
    dev=sample('dev',rng.choice(ids('dev'),128,False))
    gen=sample('gen',rng.choice(ids('gen'),128,False))
    data=[]
    for seed in range(1711,1719):
        batches=[sample('train',i) for i in np.random.default_rng(seed+1200).choice(tr,(160,16))]
        for tied in (True,False):
            torch.manual_seed(seed)
            net=m.Model().eval()
            with torch.no_grad():start=net(*batches[0][:2])
            net=convert(net,tied)
            with torch.no_grad():
                err=float((net(*batches[0][:2])-start).abs().max())
                assert err<1e-4
            opt=torch.optim.AdamW(net.parameters(),lr=.0025,betas=(.9,.98),weight_decay=.01,foreach=True)
            begin=time.time()
            for step,(x,inp,y) in enumerate(batches,1):
                opt.zero_grad(set_to_none=True)
                val=ce(net(x,inp),y)
                val.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                if step in [1,20,50,100,160]:
                    d,da,de=evalset(net,dev)
                    g,ga,ge=evalset(net,gen)
                    gap=check(net)
                    if tied:assert gap<1e-4
                    data.append(dict(seed=seed,arm='shared' if tied else 'separate',step=step,err=err,dev=d,gen=g,
                           dev_tok=da,gen_tok=ga,dev_exact=de,gen_exact=ge,gap=gap,params=sum(x.numel() for x in net.parameters())))
            save('architecture',data)
            print(seed,tied,round(d,4),round(g,4),round(time.time()-begin,2),flush=True)
