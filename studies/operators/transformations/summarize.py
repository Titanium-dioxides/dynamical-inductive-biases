"""Generate the results tables from released arrays, no PyTorch required."""
from pathlib import Path
import numpy as np,csv,hashlib
BASE=['ema','shear','rotate','reflect','oblique','frozen']
MIX=['three','without_order','without_shear','without_axis','with_rotation','three_frozen']
names=['more','parity','mod4','order']
def save(name,rows):
    if not rows:return
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(name,**filters):
    with open(name+'.csv') as f:
        return [r for r in csv.DictReader(f) if all(str(v)==r[k] for k,v in filters.items())]
def get(name,cols,**filters):
    rows=read(name,**filters)
    return np.array([[float(r[c]) for c in cols.split()] for r in rows])
def summarize():
    scores=[];extreme=[];tracks=[];interventions=[];finite=[]
    for run,rules,final in [('runs',BASE,4096),('mixtures',MIX,1536)]:
        for u in range(3):
            root=Path(run)/str(u)
            def keys(j):return dict(seed=92601+u*3+j//6,rule=rules[j%6])
            if run=='runs' and (root/'finite.csv').exists():
                with open(root/'finite.csv') as f:finite.extend(csv.DictReader(f))
            if (root/'history.npz').exists():
                with np.load(root/'history.npz') as z:log=z['log']
                assert log.shape==(final,18,11) and np.isfinite(log).all()
                for j in range(18):
                    for t in range(64,final+1,64):
                        vals=log[t-64:t,j].mean(0)
                        tracks.append(dict(**keys(j),age=t,**dict(zip(names,vals[4:8])),
                            grad=vals[8],gates_changed=vals[9],clipped=vals[10]))
            for age in ([0,512,2048,4096] if run=='runs' else [0,512,1536]):
                path=root/f'eval_{age}.npz'
                if not path.exists():continue
                with np.load(path) as f:z=dict(f)
                assert float(z['err'])<2e-5
                y=z['target'].repeat(6,0)
                assert np.array_equal(y[:,:,384:768,:3],y[:,:,768:,:3])
                assert np.all(y[:,:,384:768,3]!=y[:,:,768:,3])
                for mode in ['base','perp','rewind']:
                    if mode not in z:continue
                    v=z[mode]
                    assert v.shape==(18,7,1152,4)
                    hit=v==y
                    if mode=='rewind':assert np.array_equal(v[5::6],z['base'][5::6])
                    for j in range(18):
                        g=(z['gates'][j//6,j%6]!=z['initial'][j//6,j%6]).mean()
                        for i,n in enumerate(z['lengths']):
                            acc=hit[j,i,:384].mean(0)
                            pair=hit[j,i,384:,3].reshape(2,-1)
                            both=pair.all(0).mean()
                            flip=(v[j,i,384:768,3]!=v[j,i,768:,3]).mean()
                            if (mode=='perp' and rules[j%6]!='ema') or rules[j%6] in ['reflect','shear','rotate','without_order']:
                                assert both==flip==0
                            if mode=='base' and rules[j%6]=='ema' and n>=512:assert both==0
                            scores.append(dict(**keys(j),age=age,mode=mode,n=n,**dict(zip(names,acc)),
                                both=both,swap_accuracy=pair.mean(),flip=flip,noncommute=z['noncommute_'+mode][j],
                                gate_change=g,saturation=z['sat_'+mode][j,i],peak=z['max_'+mode][j,i],
                                state_difference=z['delta_'+mode][j,i]))
                if age==final and (root/'challenge.npz').exists():
                    with np.load(root/'challenge.npz') as f:q=dict(f)
                    tie=np.repeat([1,0],384)
                    for j in range(18):
                        for i,n in enumerate(q['lengths']):
                            h=(q['pred'][j,i]==tie).reshape(2,-1)
                            extreme.append(dict(**keys(j),n=n,both=h.all(0).mean(),accuracy=h.mean()))
                        if run=='mixtures':
                            for k in range(-1,3):
                                raw=z['base'][j,4,:384] if k<0 else q['random_swap'][j,k]
                                acc=(raw==y[j,4,:384]).mean(0)
                                pred=z['base'][j,4,384:,3] if k<0 else q['order_swap'][j,k]
                                a=q['pred'][j,4] if k<0 else q['tie_swap'][j,k]
                                interventions.append(dict(**keys(j),block=k+1,**dict(zip(names,acc)),
                                    order_pair_accuracy=(pred==y[j,4,384:,3]).mean(),tie_accuracy=(a==tie).mean()))
    save('scores',scores);save('training',tracks);save('classes',finite)
    save('near_tie',extreme);save('interventions',interventions)
    for rule in BASE+MIX:
        age=4096 if rule in BASE else 1536
        a=get('scores','more parity mod4 order both',rule=rule,age=age,n=256,mode='base')
        if len(a):print(rule,len(a),(100*a.mean(0)).round(2))
if __name__=='__main__':summarize()
