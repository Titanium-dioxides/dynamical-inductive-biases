"""Regenerate per-seed results without CUDA. Input is the archived runs directory."""
from pathlib import Path
import numpy as np, csv, hashlib
root=Path("runs")
main=('off','linked','rotor')
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def memory():
    perf=[];layers=[];probes=[];history=[]
    for D in (64,128):
        with np.load(root/f'trace_{D}.npz') as t:
            assert np.isfinite(t['dynamics']).all() and np.isfinite(t['trace']).all()
            trace=t['trace'];dyn=t['dynamics'];gates=t['gates']
            if D==64:data=str(t['data'])
            else:assert data==str(t['data'])
        for j in range(9):
            key=dict(width=D,seed=91301+j//3,rule=main[j%3])
            for a in range(0,len(trace),1024):
                hist=trace[a:a+1024,:,j].mean(0)
                history.append(dict(**key,age=a+1024,loss=hist[0],city_nll=hist[1],city_acc=hist[2]))
        ages=[0,1024,4096,12288,24576,36864,49152]
        for age in ages:
            path=root/f'eval_{D}_{age}.npz'
            if not path.exists():continue
            with np.load(path) as f:z=dict(f)
            net=root/f'net_{D}_{age}.npz'
            if net.exists():assert digest(net)==str(z['digest'])
            if age:assert np.allclose(gates[age//256-1,:,:,2:5],z['mix'])
            label=z['target']
            assert (label==label[:,::-1,:,::-1]).all() and (label!=label[...,::-1]).all()
            for j in range(9):
                key=dict(width=D,age=age,seed=91301+j//3,rule=main[j%3])
                for l in range(3):
                    g=z['grad'][:,j,l].mean(0)
                    d=dyn[max(0,age//32-128):age//32,j,l].mean(0) if age else [np.nan]*4
                    e=gates[max(0,age//256-16):age//256,j,l].mean(0) if age else [np.nan]*2
                    layers.append(dict(**key,layer=l+1,full=g[0],direct=g[1],history_ratio=g[2],cosine=g[3],direct_history_cos=g[4],
                         grad_over_w=d[0],adam_over_w=d[1],grad_adam_cos=d[2],weight_grad_cos=d[3],
                         stability=e[0],enabled=e[1],slow=z['mix'][j,l,-1]))
                for tag in ['base','halt','reverse','swap','reset']:
                    for delay in [0,2,4,8,12,16,20,24,28,32]:
                        field=tag+str(delay)
                        if field not in z:continue
                        pred=z[field][j]
                        y=label[j]
                        a=(pred==y)
                        o=(pred==y[...,::-1])
                        Dscore=(a.astype(float)-o).mean()
                        if j%3==0 or tag=='reset':assert Dscore==0
                        same=(pred[...,0]==pred[...,1]).mean()
                        assert abs(Dscore)<=1-same+1.e-10
                        tmp=z['margin_'+field][j].astype(float)
                        b=tmp.mean(axis=(0,2))
                        vote=lambda v:((v>0)+.5*(v==0)).mean()
                        perf.append(dict(**key,test=tag,delay=delay,iid=z['stream'][j,0,0],gap=z['stream'][j,1,0],
                            iid_nll=z['stream'][j,0,1],acc=a.mean(),other=o.mean(),D=Dscore,hit=(a|o).mean(),same=same,
                            joint=a.all(-1).mean(),all4=a.all(-1).all(0).mean(),single=vote(tmp),crossed=vote(b)))
            probe=root/f'probe_{D}_{age}.npz'
            if probe.exists():
                with np.load(probe) as f:
                    assert str(f['digest'])==str(z['digest'])
                    for lo,hi in [(16,48),(48,96)]:
                        p=f['pred'][:,:,lo:hi]; y=f['target'][:,:,lo:hi]
                        for j in range(9):
                            clk,cnt=(p[j]==y[j]).mean((0,1))
                            null=(p[j,:,:,1]==np.roll(y[j,:,:,1],1,0)).mean()
                            probes.append(dict(width=D,age=age,seed=91301+j//3,rule=main[j%3],lo=lo,phase=clk,count=cnt,permuted=null))
    save('history',history);save('memory',perf);save('gradient',layers);save('frozen_probe',probes)
def clock():
    rows=[];flips=[];ticks=[]
    for grp in ['clock','orbit','rep0','rep1','rep2']:
        rep=grp.startswith('rep')
        here=root/grp if rep else root
        prefix='clock' if grp=='clock' else 'orbit'
        path=here/(prefix+'_eval.npz')
        if not path.exists():continue
        with np.load(path) as f:z=dict(f)
        names=main if grp=='clock' else ('orbit','learn','bank' if rep else 'oracle')
        label=z['target']
        assert (label[:,:,:,0]==np.arange(160)%16).all()
        for j in range(9):
            seed=(91401+3*int(grp[-1]) if rep else 91301)+j//3
            key=dict(group='rep' if rep else grp,seed=seed,rule=names[j%3])
            for tag in ['base','halt','reverse','all','none','shuffle']:
                if tag not in z:continue
                if tag in ('all','none','shuffle') and j%3==0:assert (z[tag][j]==z['base'][j]).all()
                for a,b in [(16,48),(48,96),(96,160)]:
                    hit=(z[tag][j,:,a:b]==label[j,:,a:b]).mean((0,1))
                    rows.append(dict(**key,test=tag,lo=a,hi=b,phase=hit[0],count=hit[1]))
            if grp=='orbit' and j%3==1:
                t=z['ticks'].transpose(2,1,3,0)[j//3]; bits=z['bits'][j//3]
                for l in range(3):
                    u,v=[t[l][bits==k].mean() for k in [0,1]]
                    ticks.append(dict(**key,layer=l+1,gate=1,zero=u,one=v,separation=abs(u-v)))
            if rep and j%3:
                for l in range(3):
                    for k in range(1 if j%3==1 else 6):
                        u,v=z['ticks'][j,l,k]
                        ticks.append(dict(**key,layer=l+1,gate=k+1,zero=u,one=v,separation=abs(u-v)))
            if rep and (here/'flip.npz').exists():
                with np.load(here/'flip.npz') as f:
                    for n,d in enumerate(f['steps']):
                        pred=f['pred'][n,j].astype(int);y=f['target'][n,j]
                        assert ((y[0]+1)%16==y[1]).all()
                        hit=(pred==y)
                        flips.append(dict(**key,delay=d,accuracy=hit.mean(),both=hit.all(0).mean(),
                            plus_one=((pred[1]-pred[0])%16==1).mean(),unchanged=(pred[0]==pred[1]).mean(),rms=f['rms'][n,j]))
    save('timing',rows)
    if ticks:save('gates',ticks)
    if flips:save('first_bit',flips)
if __name__=='__main__':memory();clock()
