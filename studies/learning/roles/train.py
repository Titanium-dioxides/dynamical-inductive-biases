"""Paired 4-layer language modeling and associative recall. CUDA single-worker jobs."""
from lm import CompactEncoderLayer,train_stream,dump,digest,sync,cleanup
from roles import RoleBank,stack
import torch, numpy as np, time,sys,json,math,os,fcntl
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from copy import deepcopy
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
dev='cuda'
width=128
peak=.0017320508075688774
def read(f):return json.loads(Path(f).read_text())
def cfg(task):return (16,128,4096) if task=='lm' else (64,17,128)
def data(task,seed,n):
    B,T,V=cfg(task)
    if task=='lm':
        old=train_stream(seed,n//2)
        return old.unfold(2,T+1,T).reshape(n,B,T+1)
    rng=np.random.default_rng(seed)
    nrow=n*B
    def perm():return rng.random((nrow,64),dtype=np.float32).argsort(axis=1)[:,:8]
    k=perm();v=perm()+64
    jj=rng.integers(0,8,nrow)
    xx=np.stack((k,v),axis=-1).reshape(nrow,16)
    return torch.tensor(np.column_stack([xx,k[np.arange(nrow),jj],v[np.arange(nrow),jj]]).reshape(n,B,T+1),device=dev)
def evaluation(task,test=False):
    if task=='recall':return data(task,811952 if test else 811951,32)
    B,T,V=cfg(task)
    x=torch.tensor(np.load('test.npy' if test else 'monitor.npy'),device=dev,dtype=torch.long)
    return x.unfold(0,T+1,T)
class Model(nn.Module):
    def __init__(self,task,adapt):
        super().__init__()
        B,T,V=cfg(task)
        self.task=task
        self.token=nn.Embedding(V,width)
        self.pos=nn.Parameter(torch.empty(T,width))
        self.blocks=nn.ModuleList(CompactEncoderLayer(width,4,width*4) for _ in range(4))
        self.final=nn.LayerNorm(width)
        nn.init.normal_(self.token.weight,std=.02)
        nn.init.normal_(self.pos,std=.02)
        self.register_buffer('mask',torch.ones(T,T,dtype=torch.bool).tril(),persistent=False)
        self.bank=RoleBank(8,width) if adapt else None
    def forward(self,x):
        h=self.token(x)+self.pos[:x.size(1)]
        h=stack(self.blocks,h,self.mask[:x.size(1),:x.size(1)],self.bank)
        if self.task=='recall':h=h[:,-1]
        z=F.linear(self.final(h),self.token.weight)
        return z[:,64:] if self.task=='recall' else z.flatten(0,1)
def logits(m,b):
    return m(b[:,:-1]),b[:,-1]-64 if m.task=='recall' else b[:,1:].reshape(-1)
@torch.no_grad()
def evaluate(m,part):
    x=part.flatten(0,1) if m.task=='recall' else part
    loss=torch.zeros((),device=dev,dtype=torch.float64);correct=loss.clone();n=0
    for b in x.split(64):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,y=logits(m,b)
            loss+=F.cross_entropy(z,y,reduction='sum')
        correct+=(z.argmax(-1)==y).sum()
        n+=len(y)
    return [float(loss/n),float(correct/n)]
def init(seed,task,tag):
    torch.manual_seed(seed)
    return Model(task,tag!='base').to(dev)
def schedule(task,tag,n):
    w=read('table.json')['tasks'][task]
    b=w['bounds']
    ts=torch.tensor(w['tables'][tag],device=dev,dtype=torch.float32)
    return {n-b[j+1] if tag=='reverse' else b[j]:ts[j] for j in range(len(ts))}
def lr(t,n):
    warm=n//32
    return peak*(t/warm if t<=warm else .55+.45*math.cos(math.pi*(t-warm)/(n-warm)))
def capture(m,b):
    def backward():
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,y=logits(m,b)
            loss=F.cross_entropy(z,y)
        loss.backward()
        return loss
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):backward()
    torch.cuda.current_stream().wait_stream(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):loss=backward()
    return graph,loss
@torch.no_grad()
def folded(m,b):
    if m.bank is None:return 0.
    copy=deepcopy(m)
    copy.bank.fold_(copy.blocks)
    copy.bank=None
    return float((copy(b[:4,:-1])-m(b[:4,:-1])).abs().max())
def run(j,part,trial=False):
    task,seed,tag,n=(j[k] for k in ['task','seed','tag','steps'])
    t0=sync()
    m=init(seed,task,tag)
    tables=schedule(task,tag,n)
    opt=torch.optim.AdamW(m.parameters(),lr=peak,weight_decay=.01,betas=(.9,.95),fused=True)
    stream=data(task,seed,n)
    batch=stream[0].clone()
    graph,loss=capture(m,batch)
    total=0.;points=[];acc=torch.zeros((),device=dev)
    err=0.
    period=64 if task=='lm' else 32
    for t in range(n+1):
        if t%period==0:
            if t>0:
                total+=sync()-ts
                assert math.isfinite(float(acc))
            val,accuracy=evaluate(m,part)
            points.append([t,val,accuracy,total,float(acc)/period])
            acc.zero_()
            if t==n:break
            ts=sync()
        if t in tables and m.bank is not None:
            if trial:pre=m(batch[:4,:-1]).detach()
            m.bank.retie(tables[t])
            if trial:
                err=max(err,float((pre-m(batch[:4,:-1]).detach()).abs().max()))
                if t>0:
                    # Compare captured parameter gradients against eager after a change in tie structure.
                    batch.copy_(stream[t])
                    graph.replay()
                    ref=m.bank.latent.grad.clone()
                    m.zero_grad(set_to_none=False)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        z,y=logits(m,batch)
                        F.cross_entropy(z,y).backward()
                    assert torch.allclose(ref,m.bank.latent.grad,atol=1.e-5,rtol=.003)
        batch.copy_(stream[t])
        opt.param_groups[0]['lr']=lr(t+1,n)
        graph.replay()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        acc.add_(loss.detach())
    elapsed=sync()-t0
    y=[z[1] for z in points]
    area=(sum(y)-.5*(y[-1]+y[0]))/(len(y)-1)
    gap=folded(m,batch)
    assert gap<.0005 and err<.0001,(gap,err)
    stats=dict(job=j,points=points,auc=area,final=y[-1],accuracy=points[-1][2],seconds=total,elapsed=elapsed,fold_err=gap,transition_err=err if trial else None,params=sum(p.numel() for p in m.parameters()))
    if not trial:
        stats['lock']=digest('lock.json')
        # All primary choices are frozen; the final split is read exactly once per run.
        stats['terminal']=evaluate(m,evaluation(task,True))
    return stats

def validate():
    for f,h in read('lock.json').items():assert digest(f)==h,f

def pilot():
    for task in ['lm','recall']:
        n=1024 if task=='lm' else 512
        part=evaluation(task)
        x=data(task,39999,n)
        a=init(39999,task,'base')
        b=init(39999,task,'dynamic')
        assert torch.equal(a(x[0,:,:-1]),b(x[0,:,:-1]))
        del x,a,b
        for tag in ['dynamic','base']:
            z=run(dict(task=task,tag=tag,seed=39999,steps=n),part,True)
            print('pilot',task,tag,z['params'],z['seconds'],z['elapsed'],z['fold_err'],z['transition_err'],flush=True)
            cleanup()
    print('passed',flush=True)
def main(worker):
    validate()
    lock=open(f'worker{worker}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=read('jobs.json')[worker]
    start=time.time()
    parts={task:evaluation(task) for task in ('lm','recall')}
    for i,j in enumerate(jobs):
        p=Path('result_%s_%s_%s.json'%(j['task'],j['seed'],j['tag']))
        if p.exists():
            assert read(p)['lock']==digest('lock.json')
            continue
        a=run(j,parts[j['task']])
        dump(p,a)
        print(i+1,len(jobs),p.name,'training seconds',round(a['seconds'],2),'elapsed',round(time.time()-start,1),flush=True)
        cleanup()
    print('complete',worker,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    else:main(int(sys.argv[1]))
