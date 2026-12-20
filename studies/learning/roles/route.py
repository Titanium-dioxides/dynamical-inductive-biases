"""A second transfer without trainable adapters. Single-GPU jobs."""
from train import *
import random

class Reader(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,weights,*writers):
        ctx.save_for_backward(weights)
        return h
    @staticmethod
    def backward(ctx,d):
        w,=ctx.saved_tensors
        return d,None,*(c*d for c in w.unbind())

class Routed(Model):
    def __init__(self,task,tag):
        super().__init__(task,False)
        self.register_buffer('strength',torch.zeros(8,8),persistent=False)
        self.active=tag!='base'
    def embed(self,x):
        h=self.token(x)
        if self.task=='recall':
            kv=(h[:,:16:2]+h[:,1:16:2])*(.5**.5)
            h=torch.cat([kv,h[:,16:]],dim=1)
        return h+self.pos[:h.size(1)]
    def forward(self,x):
        h=self.embed(x)
        mask=self.mask[:h.size(1),:h.size(1)]
        ws=[]
        for l,b in enumerate(self.blocks):
            for f in (lambda z:b.selfatt(b.pre(z),mask),b.ff):
                v=Reader.apply(h,self.strength[len(ws),:2*l],*ws[:2*l]) if l and self.active else h
                w=f(v);ws.append(w);h=h+w
        if self.task=='recall':h=h[:,-1]
        z=F.linear(self.final(h),self.token.weight)
        return z[:,64:] if self.task=='recall' else z.flatten(0,1)

def routing(task,tag,n):
    orig=read('table.json')['tasks'][task]
    bounds=[int(t*n/orig['bounds'][-1]) for t in orig['bounds']]
    source='dynamic' if tag in ['attenuate','base'] else tag
    z=torch.tensor(orig['tables'][source],device=dev)
    cf=z@z.mT
    # Off-diagonal of L L^T is 0.5 times the measured relationship.
    if tag=='attenuate':cf=-cf
    if tag=='base':cf.zero_()
    return {n-bounds[j+1] if tag=='reverse' else bounds[j]:cf[j] for j in range(9)}

@torch.no_grad()
def check_recall(m,part):
    x=part.flatten(0,1).clone()
    scores=[]
    for way in range(3):
        if way==1:
            x[:,16]=x[:,16].roll(1,0)
        if way==2:
            x=part.flatten(0,1).clone()
            x[:,1:16:2]=x[:,1:16:2].roll(1,1)
        scores.append(evaluate(m,x.reshape_as(part))[1])
    return scores

def trial(task,n):
    torch.manual_seed(39600)
    m=Routed(task,'dynamic').cuda()
    x=data(task,39600,2)[0]
    m.strength.copy_(routing(task,'dynamic',n)[n//2- n//8])
    x=x[:3,:-1]
    w=m.blocks[0].selfatt.o.weight
    out=m(x)
    d=torch.autograd.grad(out.square().mean(),w)[0]
    m.active=False
    assert torch.equal(m(x),out)
    h=m.embed(x)
    writes=[]
    for l,b in enumerate(m.blocks):
        for f in (lambda y:b.selfatt(b.pre(y),m.mask[:h.size(1),:h.size(1)]),b.ff):
            z=h
            for i,q in enumerate(writes[:2*l]):
                z=z+m.strength[len(writes),i]*(q-q.detach())
            a=f(z);h=h+a;writes.append(a)
    if task=='recall':h=h[:,-1]
    z=F.linear(m.final(h),m.token.weight)
    z=z[:,64:] if task=='recall' else z.flatten(0,1)
    d2=torch.autograd.grad(z.square().mean(),w)[0]
    assert torch.allclose(d,d2,atol=1.e-6,rtol=1.e-4)
    print('check',task,float((d-d2).abs().max()),flush=True)
def job(task,seed,tag,n,part,trialmode=False):
    ts=sync()
    torch.manual_seed(seed)
    m=Routed(task,tag).cuda()
    starts=routing(task,tag,n)
    stream=data(task,seed,n)
    b=stream[0].clone()
    opt=torch.optim.AdamW(m.parameters(),lr=peak,betas=(.9,.95),weight_decay=.01,fused=True)
    graph,loss=capture(m,b)
    elapsed=0.;points=[]
    for t in range(n+1):
        if t%(8 if task=='recall' and t<=192 else n//16)==0:
            if t:elapsed+=sync()-then
            loss_v,acc=evaluate(m,part)
            points.append([t,loss_v,acc,elapsed])
            if t==n:break
            then=sync()
        if t in starts:m.strength.copy_(starts[t])
        b.copy_(stream[t])
        graph.replay()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.param_groups[0]['lr']=lr(t+1,n)
        opt.step()
    wall=sync()-ts
    auc=sum((a[1]+b[1])*(b[0]-a[0])/(2*n) for a,b in zip(points,points[1:]))
    assert math.isfinite(auc)
    if task=='lm':
        test=evaluation('lm',True) if not trialmode else part
    else:test=data('recall',39490 if not trialmode else 39491,32)
    final=evaluate(m,test)
    controls=check_recall(m,test) if task=='recall' else None
    return dict(task=task,seed=seed,tag=tag,n=n,points=points,auc=auc,seconds=elapsed,wall=wall,terminal=final,controls=controls,params=sum(p.numel() for p in m.parameters()))
def main(worker):
    if worker=='pilot':
        for task,n in [('lm',1024),('recall',1024)]:
            trial(task,n)
            for tag in ['base','dynamic']:
                z=job(task,39600,tag,n,evaluation(task),True)
                print(task,tag,z['seconds'],z['wall'],z['controls'],[round(p[2],3) for p in z['points']] if task=='recall' else '',flush=True)
                cleanup()
        print('passed',flush=True)
        return
    lock=open(f'route_{worker}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    validate()
    cfg=read('route_lock.json')
    for f,h in cfg['hashes'].items():assert digest(f)==h
    start=time.time()
    for i,j in enumerate(cfg['jobs'][int(worker)]):
        task,seed,tag,n=j
        f=Path(f'route_{task}_{seed}_{tag}.json')
        if f.exists():
            assert read(f)['lock']==digest('route_lock.json')
            continue
        mon=evaluation('lm') if task=='lm' else data('recall',39492,32)
        z=job(*j,mon)
        z['lock']=digest('route_lock.json')
        dump(f,z)
        print(i+1,f,round(time.time()-start,1),flush=True)
        cleanup()
    print('complete',worker)
if __name__=='__main__':main(sys.argv[1])
