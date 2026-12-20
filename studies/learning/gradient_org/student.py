"""One sublayer replacement, using only source embedding and contextual memory."""
from measure import *
from summarize import read
import time
m.D=48
m.FF=96
STEPS=192
ARMS=['original','schedule','constant','forward','backward']
torch.set_num_threads(3)
def curve():
    rows=[r for r in read('discovery_means') if r['block']=='src' and r['obj']=='fixed']
    t=np.array([int(r['step']) for r in rows])/6000.
    z=np.array([float(r['locality']) for r in rows])
    return np.interp(np.arange(STEPS+1)/STEPS,t,z-z[0])

class LexicalPath(m.Model):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.alpha=0.
        self.lex=None
        if arm!='original':
            self.dec[-1].mem.v.register_forward_pre_hook(self.route)
    def route(self,mod,args):
        h=args[0]
        local=F.layer_norm(self.lex,(m.D,))
        mix=torch.lerp(h,local,self.alpha)
        if self.arm=='forward':mix=h+(mix-h).detach()
        if self.arm=='backward':mix=mix+(h-mix).detach()
        return (mix,)
    def encode(self,x):
        mask=(x!=m.PAD)[:,None,None,:]
        h=self.embed(x)
        self.lex=h-self.pe[:h.shape[1]]
        for layer in self.enc:h=layer(h,mask)
        return self.eout(h),mask

def pack(split,rng,count):
    ds=m.dataset(split)
    ids=np.array([i for i,(x,y) in enumerate(ds) if len(x)<=8 and len(y)<=49])
    x,b=m.padded(split,rng.choice(ids,count,replace=False),8,48,'cpu')
    return x,b[:,:-1],b[:,1:]

def ce(h,y):
    return F.cross_entropy(h.flatten(0,1),y.reshape(-1),ignore_index=0)
@torch.no_grad()
def evaluate(net,data):
    x,ins,tgt=data
    h=torch.cat([net(a,b) for a,b in zip(x.split(32),ins.split(32))])
    ok=h.argmax(-1).eq(tgt)
    return float(ce(h,tgt)),float(ok[tgt!=0].float().mean()),float((ok|tgt.eq(0)).all(1).float().mean())

def train(seed,arm,batches,dev,gen,probe,profile):
    torch.manual_seed(seed)
    net=LexicalPath(arm).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,betas=(.9,.98),weight_decay=.01,foreach=True)
    data=[];diagnostics=[];elapsed=0
    for step in range(STEPS+1):
        net.alpha=float(profile[step] if arm!='constant' else profile[-1])
        if step:
            x,ins,tgt=batches[step-1]
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss=ce(net(x,ins),tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            elapsed+=time.perf_counter()-start
        if step%16==0:
            d,dt,de=evaluate(net,dev);g,gt,ge=evaluate(net,gen)
            data.append(dict(seed=seed,arm=arm,step=step,alpha=net.alpha,dev=d,gen=g,dev_token=dt,gen_token=gt,dev_exact=de,gen_exact=ge,seconds=elapsed))
        if step in [0,32,96,192]:
            for r in measure(net,probe,seed,step):
                if r['block'] in ('src','dec.1.mem.q','dec.1.mem.k','dec.1.mem.v','dec.1.mem.o'):
                    diagnostics.append(dict(arm=arm,**r))
    return data,diagnostics

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=2011)
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--stem',default='students')
    args=p.parse_args()
    rng=np.random.default_rng(62812)
    dev=pack('dev',rng,160)
    gen=pack('gen',rng,160)
    probe=corpus(1)
    profile=curve()
    data=[];diag=[]
    print('mix',profile[[0,32,96,192]],flush=True)
    for seed in range(args.start,args.start+args.n):
        batch=pack('train',np.random.default_rng(seed+779),STEPS*16)
        stream=list(zip(*(t.split(16) for t in batch)))
        for arm in np.random.default_rng(seed+774).permutation(ARMS):
            run,metrics=train(seed,arm,stream,dev,gen,probe,profile)
            data+=run;diag+=metrics
            print(seed,arm,round(run[-1]['gen'],3),round(run[-1]['seconds'],2),flush=True)
            save(args.stem,data)
            save(args.stem+'_grad',diag)
