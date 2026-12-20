"""Paired intervals over training seeds, conditional on tasks and eval subsets."""
from pathlib import Path
import csv,numpy as np
ROOT=Path(__file__).resolve().parent
def read(name):
    return list(csv.DictReader(open(ROOT/(name+'.csv'),newline='',encoding='utf8')))
def by_seed(rows,arm,key,step=None):
    selected=[r for r in rows if r['arm']==arm and (step is None or int(r['step'])==step)]
    return np.array([np.mean([float(r[key]) for r in selected if int(r['seed'])==seed])
            for seed in sorted({int(r['seed']) for r in selected})])
def diff(a,b):
    z=a-b
    crit={8:2.364624,16:2.13145}[len(z)]
    e=crit*z.std(ddof=1)/np.sqrt(len(z))
    return [round(float(x),7) for x in (z.mean(),z.mean()-e,z.mean()+e)]
r=read('survey')
assert len(r)==16*4*6*2
for step in [0,1000,3000,6000]:
    print('alignment',step,*[round(np.mean([float(t['corr']) for t in r if t['kind']==k and int(t['step'])==step]),5) for k in ('vo','qk')])
q=read('qwen')
print('qwen',len(q),*[round(np.mean([float(t[k]) for t in q]),6) for k in ('aligned','other','reverse')])
a=read('adapt')
assert len(a)==16*8*3
print('adapt max diff',max(float(t['err']) for t in a))
for k in ['corr','learn','transfer','relative','other']:
    u,v,w=[by_seed(a,x,k) for x in ('trained','balanced','inverse')]
    print(k,*np.array([u.mean(),v.mean(),w.mean()]).round(8),'balanced-trained',diff(v,u),'inverse-trained',diff(w,u))
s=read('scratch')
print('initialization',len(s),'max diff',max(float(t['err']) for t in s))
arms=['initial','balanced','inverse']
if (ROOT/'architecture.csv').exists():
    arch=read('architecture')
    print('architecture',len(arch),'max diff',max(float(t['err']) for t in arch))
    for name in ('shared','separate'):
        q=[t for t in arch if t['arm']==name and int(t['step'])==160]
        if q:print(name,'params',q[0]['params'],'gap',np.mean([float(t['gap']) for t in q]))
    if len(arch)==80:
        arms+=['shared','separate']
        s+=arch
print('arms',arms)
for step in [1,20,50,100,160]:
    for key in ['dev','gen','dev_tok','gen_tok','dev_exact','gen_exact']:
        b=[by_seed(s,arm,key,step) for arm in arms]
        assert all(len(x)==8 for x in b)
        print(step,key,*np.array([x.mean() for x in b]).round(6))
        if step==160:
            print('balanced-initial',diff(b[1],b[0]),'inverse-initial',diff(b[2],b[0]))
            if len(b)==5:print('shared-initial',diff(b[3],b[0]),'shared-separate',diff(b[3],b[4]))

