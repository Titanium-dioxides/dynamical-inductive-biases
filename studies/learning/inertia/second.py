import train
from train import *
from moment import MomentInertia
step_base=train.stepper
def step(m,b,opt,rule,active):
    if rule is None:return step_base(m,b,opt,rule,active)
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z,a=m(b[:,:-1])
        loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    gain,align=rule.before_step(opt)
    opt.step()
    pre,post=rule.after(1+(gain-1)*active)
    x=torch.stack([v.detach().float().square().mean((0,1))*d.square().sum(0) for v,(_,d) in zip(a,rule.pairs)])
    return loss.detach(),(pre,post,align.squeeze(1),x),gain
# The common runner clears the trace after CUDA capture. This sentinel has no storage.
class Rule(MomentInertia):
    trace=torch.empty(0)
def install():
    train.PathInertia=Rule
    train.stepper=step
def main(w):
    install()
    if w=='plan':
        assert not Path('second_lock.json').exists()
        jobs=[[],[]]
        for i in range(12):
            s=80201+i
            a=[[s,o,t] for o in ['local','mixed'] for t in ['agree','cosine','reverse','zero','shuffle']]
            random.Random(s+29).shuffle(a)
            jobs[i%2].extend(a)
        write('second_lock.json',dict(jobs=jobs,hashes={f:sha(f) for f in ['second.py','moment.py','second.md','lock.json','train.py','streams.py','inertia.py','clusters.json']}))
        return
    spec=read('second_lock.json')
    for p,h in spec['hashes'].items():assert sha(p)==h
    start=clock()
    for i,(s,o,t) in enumerate(spec['jobs'][int(w)]):
        p=Path(f'new_{s}_{o}_{t}.npz')
        if not p.exists():
            a=trial(s,o,t)
            assert a['norm_error']<2e-5
            np.savez_compressed(p,**a,lock=sha('second_lock.json'))
            del a
            clean()
        print(i+1,p,round(clock()-start,1),flush=True)
    print('complete',w)
if __name__=='__main__':main(sys.argv[1])
