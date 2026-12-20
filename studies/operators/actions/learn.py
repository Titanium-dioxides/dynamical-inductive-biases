"""Supervised sufficiency experiments on frozen LM event features. No answer is input to a query."""
from geometry import *
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import numpy as np
import itertools,csv,time,sys
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
transform.freq=torch.arange(1,7,device='cuda',dtype=torch.float32)
SEEDS=range(94101,94107)
TABLES=np.array(list(itertools.product(range(4),repeat=4)))
ORDER=np.array(list(itertools.permutations(range(4))))
split=np.random.default_rng(1962).permutation(256)
train,test=TABLES[split[:192]],TABLES[split[192:]]
o=np.random.default_rng(1963).permutation(24)
old,new=ORDER[o[:18]],ORDER[o[18:]]
def data(rng,task,n,mode):
    if task=='lookup':
        table=test if mode!='train' else train
        perms=new if mode!='train' else old
        if mode in ('clean','rewrite'):
            v=np.repeat(table,len(perms),axis=0)
            key=np.tile(perms,(len(table),1))
            n=len(v)
        else:
            v=table[rng.integers(len(table),size=n)]
            key=perms[rng.integers(len(perms),size=n)]
        val=np.take_along_axis(v,key,1)
        if mode=='rewrite':
            # One stale write to every key, then a complete new table.
            key=np.concatenate((key[:,::-1],key),1)
            val=np.concatenate(((val[:,::-1]+rng.integers(1,4,val.shape))%4,val),1)
        query=np.tile(np.arange(4),n)
        key=np.column_stack((key.repeat(4,0),query))
        val=np.column_stack((val.repeat(4,0),np.zeros(len(query),dtype=int)))
        label=v.reshape(-1,1)
    else:
        length=16 if mode=='train' else 64
        key=rng.integers(0,4,(n,length))
        val=rng.integers(0,4,key.shape)
        label=np.cumsum((key==0) if task=='count4' else key,1)%4
    return tuple(torch.as_tensor(x,device='cuda',dtype=torch.long) for x in (key,val,label))

def whiten(x):
    x=x-x.mean(0,keepdim=True)
    return F.normalize(x,dim=-1)

class Trial(nn.Module):
    def __init__(self,seed,task):
        super().__init__()
        self.lookup=task=='lookup'
        low,top=torch.load(f'features_{seed}.pt',weights_only=True)
        self.low=whiten(low.cuda())
        self.top=whiten(top.cuda())
        g=torch.Generator(device='cuda').manual_seed(seed)
        def param(n,k,scale):
            return nn.Parameter((torch.randn(n,k,device='cuda',generator=g)*scale).expand(M,-1,-1).clone())
        # Equally sized write and output paths. One scalar projection for both upper controls.
        self.write=param(low.shape[1],12,.25)
        self.bias=param(1,12,.12)
        self.ctrl=param(top.shape[1],1,.22)
        self.offset=param(1,1,.04)
        self.hid=param(24 if self.lookup else 12,48,.24)
        self.bias2=param(1,48,.08)
        self.out=param(48,4,.12)
        if self.lookup:self.query=param(top.shape[1],12,.25)
    def angles(self):
        return math.pi*torch.tanh((self.top@self.ctrl+self.offset).squeeze(-1))
    def forward(self,key,val,mode='normal'):
        vals=(self.low@self.write+self.bias).tanh()
        theta=self.angles()
        a=theta[:,key]
        q=vals[:,key*4+val]
        if self.lookup:
            # A query never contributes a value write. Head sees the true query in all interventions.
            q=torch.cat((q[:,:,:-1],torch.zeros_like(q[:,:,-1:])),2)
            if mode=='wrong_angle':a=torch.cat((a[:,:,:-1],theta[:,(key[:,-1:]+1)%4]),2)
            z=history(q,a,mode=='off')[:,:,-1]/RHO
            context=(self.top@self.query)[:,key[:,-1]].tanh()
            z=torch.cat((z/(1-RHO),context),-1)
        else:
            z=history(q,a,mode=='off').flatten(1,2)/(1-RHO)
        logits=F.gelu(z@self.hid+self.bias2)@self.out
        return logits.reshape(M,len(key),-1,4)

@torch.no_grad()
def evaluate(net,seed,task,steps,writer):
    rng=np.random.default_rng([seed,8116])
    for kind in (['clean','rewrite'] if net.lookup else ['sequence']):
        key,val,y=data(rng,task,512,kind)
        for mode in (['normal','off','wrong_angle'] if net.lookup else ['normal','off']):
            logits=net(key,val,mode)
            assert torch.isfinite(logits).all()
            pred=logits.argmax(-1)
            if mode=='normal':ref=pred
            if mode=='off':assert torch.equal(ref[0],pred[0])
            if mode=='wrong_angle':assert torch.equal(ref[:6],pred[:6])
            for lo,hi in ([(0,1)] if net.lookup else [(0,4),(4,16),(16,32),(32,64)]):
                hit=(pred[:,:,lo:hi]==y[:,lo:hi]).float()
                acc=hit.mean((1,2)).tolist()
                allok=hit.reshape(M,-1,4).prod(2).mean(1).tolist()
                for i,arm in enumerate(ARMS):
                    writer.writerow([seed,task,steps,kind,mode,lo+1,hi,arm,acc[i],allok[i],*net.angles()[i].tolist()])
            if mode=='normal' and steps>0:
                print(seed,task,kind,'last range',np.round(acc,3),flush=True)
                np.savez_compressed(f'{task}_{seed}_{kind}.npz',key=key.cpu().numpy(),val=val.cpu().numpy(),pred=pred.cpu().numpy(),target=y.cpu().numpy())

def fit(seed,task,steps,writer):
    rng=np.random.default_rng([seed,63452])
    net=Trial(seed,task)
    batch=64 if net.lookup else 48
    # Static input buffers, graph captured after warmup. Reuse only the graph, no pilot weights.
    buf=data(rng,task,batch,'train')
    opt=torch.optim.AdamW(net.parameters(),lr=.006 if net.lookup else .003,weight_decay=.001,capturable=True,fused=True)
    init=[p.detach().clone() for p in net.parameters()]
    def step():
        opt.zero_grad(set_to_none=True)
        k,v,y=buf
        logits=net(k,v)
        l=F.cross_entropy(logits.flatten(0,2),y.expand(M,-1,-1).reshape(-1),reduction='none').reshape(M,-1).mean(1)
        l.sum().backward()
        opt.step()
        return l.detach()
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):step()
    torch.cuda.current_stream().wait_stream(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):loss=step()
    with torch.no_grad():
        for p,v in zip(net.parameters(),init):
            p.copy_(v)
            for u in opt.state[p].values():u.zero_()
    evaluate(net,seed,task,0,writer)
    for t in range(steps):
        for x,value in zip(buf,data(rng,task,batch,'train')):x.copy_(value)
        graph.replay()
        if t%256==0:assert torch.isfinite(loss).all()
    evaluate(net,seed,task,steps,writer)
    torch.save(net.state_dict(),f'{task}_{seed}.pt')
if __name__=='__main__':
    smoke='--smoke' in sys.argv
    for seed in ([94101] if smoke else SEEDS):
        for task in ['lookup','count4','sum4']:
            start=time.monotonic()
            name=f'{task}_{seed}.csv'
            path=Path(name)
            if path.exists():continue
            tmp=path.with_suffix('.part')
            with tmp.open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow('seed task steps kind mode lo hi arm accuracy all4 a0 a1 a2 a3'.split())
                fit(seed,task,12 if smoke else (1600 if task=='lookup' else 2400),writer)
            tmp.replace(path)
            print('done',name,round(time.monotonic()-start,2),flush=True)
