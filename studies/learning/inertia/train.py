import torch,sys,time,gc,random
from torch import nn
from torch.nn import functional as F
from streams import *
from inertia import PathInertia
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
dev='cuda';D=128;L=4;V=4096
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.out=nn.Linear(D,D)
        self.norm=nn.LayerNorm(D);self.up=nn.Linear(D,4*D);self.down=nn.Linear(D*4,D)
    def forward(self,h):
        n,t,_=h.shape
        q,k,v=self.qkv(self.ln(h)).reshape(n,t,3,4,D//4).permute(2,0,3,1,4).unbind()
        h=h+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(n,t,D))
        a=F.gelu(self.up(self.norm(h)))
        return h+self.down(a),a
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(V,D)
        self.pos=nn.Parameter(torch.empty(T,D))
        self.blocks=nn.ModuleList([Layer() for _ in range(L)])
        self.norm=nn.LayerNorm(D)
        nn.init.normal_(self.pos,std=.02);nn.init.normal_(self.token.weight,std=.02)
    def forward(self,x):
        h=self.pos+self.token(x)
        acts=[]
        for b in self.blocks:
            h,a=b(h);acts.append(a)
        return F.linear(self.norm(h),self.token.weight),acts
def clock():
    torch.cuda.synchronize();return time.perf_counter()
def capture(f):
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):f()
    torch.cuda.current_stream().wait_stream(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=f()
    return graph,out
@torch.no_grad()
def evaluate(m,panel):
    x=panel.flatten(0,1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits,a=m(x[:,:-1])
        loss=F.cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1),reduction='none').reshape(8,-1).mean(1)
    # held-out functional profile: centralize each path against the other topics
    power=torch.stack([v.float().square().reshape(8,-1,4*D).mean(1)*b.down.weight.square().sum(0) for b,v in zip(m.blocks,a)],1)
    log=power.clamp_min(1.e-12).log()
    pref=log-log.mean(0,keepdim=True)
    return loss,pref.topk(64,-1).indices
def stepper(m,b,opt,rule,active):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z,a=m(b[:,:-1])
        loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    if rule is not None:
        gain,align,x=rule.before(a)
    opt.step()
    if rule is None:return loss.detach(),None,None
    pre,post=rule.after(1+(gain-1)*active)
    return loss.detach(),(pre,post,align.squeeze(1),x),gain
def trial(seed,order,tag,strength=.35):
    torch.manual_seed(seed)
    dataset,mon,end,labels=streams(seed,order)
    x,mon,end=[torch.tensor(t,dtype=torch.long,device=dev) for t in [dataset,mon,end]]
    m=Net().cuda()
    baseline=[p.detach().clone() for p in m.parameters()]
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,betas=(.9,.95),weight_decay=.01,capturable=True,fused=True)
    pairs=[(b.up.weight,b.down.weight) for b in m.blocks]
    rule=None if tag=='plain' else PathInertia(pairs,tag,0. if tag=='zero' else strength)
    b=x[0].clone();active=torch.zeros((),device=dev)
    g,(loss,aux,gain)=capture(lambda:stepper(m,b,opt,rule,active))
    eg,(ev,paths)=capture(lambda:evaluate(m,mon))
    with torch.no_grad():
        for p,r in zip(m.parameters(),baseline):p.copy_(r)
        for state in opt.state.values():
            for a in state.values():a.zero_()
        if rule is not None:rule.trace.zero_()
    ls=torch.zeros(W+N,device=dev)
    if rule is not None:
        energy=torch.empty(N,2,L,4*D,device=dev)
        align=torch.empty(N,L,device=dev)
        scores=torch.empty(N,L,4*D,device=dev)
    points=[];picks=[];seconds=0.
    for t in range(W+N+1):
        if t==W:active.fill_(1)
        if t>=W and (t-W)%8==0:
            if t>W:seconds+=clock()-tic
            eg.replay()
            points.append(ev.tolist());picks.append(paths.cpu().numpy().astype('i2'))
            if t==W+N:break
            tic=clock()
        b.copy_(x[t]);g.replay();ls[t].copy_(loss)
        if t>=W and rule is not None:
            i=t-W
            energy[i,0].copy_(aux[0]);energy[i,1].copy_(aux[1]);align[i].copy_(aux[2]);scores[i].copy_(aux[3])
    final=torch.stack([evaluate(m,q)[0] for q in end.split(16,1)]).mean(0).tolist()
    stats={}
    if rule is not None:
        power=energy.sum(-1)
        stats=dict(norm_error=float((power[:,0]/power[:,1]-1).abs().max()),align=align.cpu().numpy(),exposure=scores.topk(64,-1).indices.cpu().numpy().astype('i2'),hot=energy.topk(64,-1).indices.cpu().numpy().astype('i2'))
    return dict(points=np.array(points),paths=picks,loss=ls.cpu().numpy(),terminal=final,seconds=seconds,labels=labels,seed=seed,order=order,tag=tag,strength=strength,params=sum(p.numel() for p in m.parameters()),data=hashlib.sha256(dataset.tobytes()).hexdigest(),**stats)
def clean():gc.collect();torch.cuda.empty_cache()
def pilot():
    for tag in ['plain','zero','multi']:
        a=trial(80100,'local',tag)
        print(tag,a['seconds'],a['params'],a.get('norm_error'),a['loss'][0],a['points'][::16].mean(1),np.mean(a['terminal']),np.mean(a.get('align',0)),flush=True)
        if tag=='plain':ref=a
        if tag=='zero':
            print('zeros',np.max(abs(a['loss']-ref['loss'])))
            assert np.array_equal(a['loss'],ref['loss'])
        assert np.array_equal(a['loss'][:W+1],ref['loss'][:W+1])
        clean()
    print('passed')
if __name__=='__main__':pilot()
