from report import *
data=[np.load(f'functional_{seed}.npz') for seed in range(10201,10209)]
assert all(str(x['code'])==sha('effects.py') for x in data)
a=np.stack([x['obs'] for x in data])
assert a.shape==(8,9,12,32,2,9)
d=a[...,0]
print('support',d.min(),d.max())
assert abs(d-.01).max()<=.0005
g=a[...,1:3].mean(-1)/d
i=abs(a[...,3:7]).mean(-1)/d
scores={'G':g,'I':i,'S':g-i,'KL':a[...,7],'delta_nll':a[...,8],'abs_nll':abs(a[...,8])}
out=[];seeds=[];by=[]
for j,t in enumerate(steps):
    for l in range(12):
        vals={k:v[:,j,l].mean((1,2)) for k,v in scores.items()}
        row=dict(t=t,module='AF'[l%2]+str(l//2+1))
        out.append(dict(**row,**{k:w.mean() for k,w in vals.items()}))
        for s in range(8):
            seeds.append(dict(**row,seed=10201+s,**{k:w[s] for k,w in vals.items()}))
    for typ in (0,1):
        row=dict(t=t,module='AF'[typ])
        for k,v in scores.items():
            x=v[:,j,typ::2].mean((1,2,3));row[k]=x.mean()
            row[k+'_holdout']=v[4:,j,typ::2,16:].mean()
        by.append(row)
        print(t,row['module'],*[round(row[k],5) for k in ['G','I','S','S_holdout']],round(row['KL']*1e6,4))
write('edits_by_module',out);write('edits_by_type',by);write('edits_by_seed',seeds)
gap=[];rows=[]
for j,t in enumerate(steps):
    for name,v in scores.items():
        dt=v[:,j,1::2].mean((1,2,3))-v[:,j,::2].mean((1,2,3))
        gap.append(dict(t=t,metric=name,**desc(dt)))
write('F_minus_A',gap)
spec=np.stack([np.load(f'specific_{s}.npz')['graphs'] for s in range(10205,10209)]).mean((0,2))
for j,t in enumerate(steps):
    for k,tag in enumerate(['same','mismatch']):
        rows.append(dict(t=t,condition=tag,**summarize(spec[j,k])))
write('specificity',rows)
