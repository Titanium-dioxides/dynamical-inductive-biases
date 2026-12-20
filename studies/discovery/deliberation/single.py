"""Exploratory single-query thresholds and timing controls, fixed using earlier batches."""
from anticipate import *
seen={r['text'].split('\n')[0] for r in bank(0,48)}
train=[collect(j,seen) for j in [1,2]]
t=np.concatenate([z['stop'] for z in train])
x=np.concatenate([z['states'][:,4] for z in train])[t>=256]
x0=np.concatenate([z['states'][:,0] for z in train])[t>=256]
y=(t[t>=256]<384).astype(float)
seen.update(r['text'].split('\n')[0] for r in bank(3,96))
z=collect(4,seen)
out=[]
for j in [2,3]:
    cut=z['budgets'][j]
    b=z['stop']>=cut
    cutoff=np.median(np.concatenate([d['conf'][d['stop']>=cut,list(d['budgets']).index(cut)] for d in train]))
    end=z['stop'][b]<cut+128
    initial=fit(x0,z['states'][b,0],y)
    print(cut,'initial AUC',auc(end,initial))
    gate=b & (z['conf'][:,j]>cutoff)
    answer=np.where(gate,z['ok'][:,j],z['ok'][:,-1])
    delta=answer-z['ok'][:,-1]
    cost=np.minimum(z['stop'],np.where(gate,cut,640))
    extra=np.sum(b & ~gate)*5/len(b)
    l,u=ci(delta)
    row=dict(step=cut,initial_auc=auc(end,initial),threshold=cutoff,n=len(b),exit=int(gate.sum()),accuracy=answer.mean(),lost=int((delta<0).sum()),gain=int((delta>0).sum()),mean_tokens=cost.mean(),extra_branch=extra,diff=delta.mean(),lo=l,hi=u)
    out.append(row)
    print(row)
write('single',out)
