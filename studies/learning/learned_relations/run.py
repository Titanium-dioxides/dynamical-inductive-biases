"""Paired COGS comparison on eight fresh seeds, no validation feedback."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from controller import LearnedRelations, norm, move

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'adaptive_transformer'))
from benchmark import convert, optimizer, m, pack, ce, evaluate, UpdateController

MODES = ('base','fixed','learned','shuffled')


def save(name, rows):
    if rows:
        with (ROOT/(name+'.csv')).open('w',newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


@torch.no_grad()
def stats(ctrl, seed, mode, step):
    for b in ctrl.banks:
        r = b.graph()
        assert torch.isfinite(r).all()
        assert (r-r.mT).abs().max()<1.e-6
        assert r.diagonal(dim1=1,dim2=2).count_nonzero()==0
        u = b.previous
        v = move(u,r)
        err = ((norm(v)-norm(u)).abs()/norm(u).clamp_min(1.e-15)).max().item()
        assert err < 2.e-6
        c = r.shape[-1]
        # Actual absolute off-diagonal influence per channel.
        positive = r.relu().sum(-1).mean()
        negative = (-r).relu().sum(-1).mean()
        yield dict(seed=seed,mode=mode,step=step,block='attn' if c==48 else 'ff',
                   positive=float(positive),negative=float(negative),
                   change=float((norm(v-u)/norm(u).clamp_min(1.e-15)).mean()),
                   max_edge=float(r.abs().max()),norm_err=err,
                   pos_strong=float((r>.05).sum()/r.shape[0]/c),
                   neg_strong=float((r<-.05).sum()/r.shape[0]/c),
                   channels_std=float(b.offsets.std(dim=2).mean()))


def run(seed,mode,batches,dev,gen):
    torch.manual_seed(seed)
    net=m.Model().eval()
    x,y,_=batches[0]
    with torch.no_grad():
        logits=net(x,y)
        if mode!='base':
            convert(net)
        assert torch.equal(logits,net(x,y))
    opt=optimizer(net)
    learned=mode in ('learned','shuffled')
    if learned:
        ctrl=LearnedRelations(net,shuffle_seed=(seed+771 if mode=='shuffled' else None))
    elif mode=='fixed':
        ctrl=UpdateController(net,mode='always')
    curves=[]; diagnostics=[]; probes=[]
    elapsed=0.
    for t in range(193):
        if t:
            x,ins,y=batches[t-1]
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            ce(net(x,ins),y).backward()
            if learned:
                ctrl.step(opt)
            else:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                if mode=='base':
                    opt.step()
                else:
                    ctrl.step(opt)
            elapsed+=time.perf_counter()-start
            if learned and t>8 and t%4==0:
                diagnostics.extend(stats(ctrl,seed,mode,t))
        if t%16==0 or 81<=t<=144:
            g,gt,ge=evaluate(net,gen)
            probes.append(dict(seed=seed,mode=mode,step=t,gen=g,seconds=elapsed))
            if t%16==0:
                d,dt,de=evaluate(net,dev)
                curves.append(dict(seed=seed,mode=mode,step=t,gen=g,dev=d,gen_tok=gt,
                                   dev_tok=dt,gen_exact=ge,dev_exact=de,seconds=elapsed))
    if learned:
        ref=m.Model().eval()
        ref.load_state_dict(net.state_dict())
        with torch.no_grad():
            assert torch.equal(net(x,ins),ref(x,ins))
        if seed==7901 and mode=='learned':
            torch.save(dict(weights=net.state_dict(),controller=ctrl.training_state(),
                            adamw=opt.state_dict(),seed=seed),ROOT/'example.pt')
    return curves,probes,diagnostics


def main():
    torch.set_num_threads(3)
    rng=np.random.default_rng(791734)
    dev,gen=pack('dev',rng,192),pack('gen',rng,192)
    optimizer(m.Model())
    outputs={'curves':[], 'probes':[], 'relations':[]}
    for seed in range(7901,7909):
        data=pack('train',np.random.default_rng(seed+780),3072)
        batches=list(zip(*(a.split(16) for a in data)))
        for mode in np.random.default_rng(seed+8822).permutation(MODES):
            start=time.perf_counter()
            result=run(seed,mode,batches,dev,gen)
            for name,rows in zip(outputs,result):
                outputs[name]+=rows
                save(name,outputs[name])
            z=result[0][-1]
            print(seed,mode,round(z['gen'],5),round(z['seconds'],2),
                  round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    main()
