"""Exploratory per-seed comparison, keeping retention and revision distinct."""
from summarize import *
rows=list(csv.DictReader(open('stress_seeds.csv')))
scores={(int(r['seed']),r['method'],r['kind'],r['scenario'],int(r['step'])):float(r['locations']) for r in rows}
def metric(m,k,tag,j):
    return np.array([scores[s,m,k,tag,j] for s in SEEDS])
out=[]
for name,tag,step in [('hold','overlap',32),('change','revision',1),('confirm','revision',4)]:
    for m in METHODS:
        get=lambda k:metric(m,k,tag,step)
        values=[get(k) for k in KINDS]
        x=np.mean(values,0)
        ref=np.mean([metric('adaptive',k,tag,step) for k in KINDS],0)
        for contrast,d in [('mean',x),('adaptive_minus',ref-x),('home_minus_visit',values[2]-values[0]),
                           ('home_minus_work',values[2]-values[1]),('work_minus_visit',values[1]-values[0])]:
            out.append(dict(test=name,method=m,contrast=contrast,**interval(d)))
save('tradeoff',out)
gates=[]
for s in SEEDS:
    with np.load(f'runs/train_{s}.npz') as z:
        g=z['gates']
        for i in range(3):
            eligible=np.flatnonzero(g[:,i,1])
            gates.append(dict(seed=s,layer=i+1,first_step=256*(eligible[0]+1) if len(eligible) else 0,
               updates=len(eligible),fast=g[-1,i,2],mid=g[-1,i,3],slow=g[-1,i,4]))
save('activation_windows',gates)
binding=[]
for kind in KINDS:
    for m in METHODS:
        a=[r for r in rows if r['kind']==kind and r['method']==m and r['scenario']=='overlap' and r['step']=='32']
        binding.append(dict(kind=kind,method=m,**interval([2*float(r['person'])-float(r['correct_pair']) for r in a])))
save('within_set',binding)
