from pathlib import Path
import csv,json,hashlib
import numpy as np
from tasks import bank
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
    with open(p+'.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def collect(split,seen):
    batch={3:24,4:48}.get(split,96)
    full=bank(split,4*batch)
    zs=[np.load(f'run_{split}_{j}.npz') for j in range(4)]
    for j,z in enumerate(zs):
        assert json.loads(str(z['rows']))==full[j*batch:(j+1)*batch]
        assert str(z['code'])==sha('readout.py') and str(z['tasks'])==sha('tasks.py')
        assert np.array_equal(z['budgets'],zs[0]['budgets'])
    mask=[]
    for r in full:
        q=r['text'].split('\n')[0]
        mask.append(q not in seen)
        seen.add(q)
    rows=[r for r,v in zip(full,mask) if v]
    result={k:np.concatenate([z[k] for z in zs])[mask] for k in ['logp','stop','features','length','states']}
    a=result['logp']
    assert all(np.isfinite(z).all() for z in result.values())
    pred=a.argmax(2)
    correct=(pred==np.array([r['y'] for r in rows])[:,None]).astype(float)
    conf=np.exp(a.max(2))/np.exp(a).sum(2)
    for j,t in enumerate(zs[0]['budgets'][:-1]):
        i=result['stop']<=t
        assert (pred[i,j]==pred[i,j+1]).all()
    return dict(**result,conf=conf,pred=pred,ok=correct,kind=np.array([r['kind'] for r in rows]),budgets=zs[0]['budgets'],idx=np.flatnonzero(mask))
def curves(z,prefix):
    out=[]
    for k in ['all']+sorted(set(z['kind'])):
        sel=(z['kind']==k) if k!='all' else np.ones(len(z['ok']),bool)
        for j,t in enumerate(z['budgets']):
            a=z['ok'][sel,j];b=z['ok'][sel,max(j-1,0)]
            stop=z['stop'][sel]
            out.append(dict(kind=k,t=t,n=len(a),accuracy=a.mean(),mean_tokens=np.minimum(t,stop).mean(),natural=int((stop<t).sum()),fixed=int((a>b).sum()),spoiled=int((a<b).sum()),mass=np.exp(z['logp'][sel,j]).sum(-1).mean(),confidence=z['conf'][sel,j].mean()))
            if k=='all':print(out[-1])
    write(prefix+'_curve',out)
def ci(d):
    rng=np.random.default_rng(61234)
    v=rng.choice(d,(5000,len(d))).mean(1)
    return np.quantile(v,[.025,.975])
def fit(x,z,y):
    x=x.astype(float);z=z.astype(float)
    mu=x.mean(0)
    def unit(v):
        v=v-mu
        return (v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)).reshape(len(v),-1)/np.sqrt(v.shape[1])
    a,b=unit(x),unit(z)
    return (b@a.T)@np.linalg.solve(a@a.T+.5*np.eye(len(a)),y-y.mean(0))+y.mean(0)
def take(s):
    p=np.zeros(len(s))
    p[np.argsort(-s,kind='stable')[:len(s)//2]]=1
    return p
def main():
    seen={r['text'].split('\n')[0] for r in bank(0,48)}
    dev=collect(1,seen);z=collect(2,seen)
    print('dev',len(dev['ok']),'test',len(z['ok']))
    curves(z,'test')
    j=3;assert z['budgets'][j]==128
    early=z['ok'][:,j];late=z['ok'][:,-1];diff=late-early
    y=dev['ok'][:,-1]-dev['ok'][:,j]
    x=dev['states'][:,j];v=z['states'][:,j]
    new=fit(x,v,y)
    current=fit(x,v,1-dev['ok'][:,j])
    oof=np.zeros(len(y))
    for group in range(4):
        i=np.arange(len(y))%4==group
        oof[i]=fit(x[~i],x[i],y[~i])
    thresh=np.median(oof)
    raw=dict(hidden=new,wrong=current,uncertain=1-z['conf'][:,j],continue_token=-z['features'][:,97:129,0].max(-1),entropy=z['features'][:,97:129,1].mean(-1),length=z['length'].astype(float))
    for h,layer in enumerate([9,18,27,36]):raw['layer'+str(layer)]=fit(x[:,h:h+1],v[:,h:h+1],y)
    family=np.zeros(len(v));within=family.copy();transfer=family.copy();within_conf=family.copy()
    kinds=sorted(set(z['kind']))
    for k in kinds:
        a=dev['kind']==k;b=z['kind']==k
        family[b]=y[a].mean()
        within[b]=take(new[b])
        within_conf[b]=take(raw['uncertain'][b])
        transfer[b]=take(fit(x[~a],v[b],y[~a]))
    raw['family']=family
    k=len(diff)//2
    choices={key:take(s) for key,s in raw.items()}
    choices.update(random=np.full(len(diff),k/len(diff)),threshold=(new>=thresh).astype(float),within=within,within_conf=within_conf,transfer=transfer,oracle=take(diff))
    result={};out=[]
    for tag,decision in choices.items():
        actual=early+decision*diff
        result[tag]=actual
        cost=np.minimum(z['stop'],128)+decision*(np.minimum(z['stop'],384)-np.minimum(z['stop'],128))
        out.append(dict(policy=tag,accuracy=actual.mean(),allocated=decision.sum(),cost=cost.mean(),fix=decision[diff>0].sum(),spoil=decision[diff<0].sum(),gain=actual.mean()-early.mean()))
    result['fixed256']=z['ok'][:,4]
    for r in out:print(r['policy'],*[round(float(x),5) for x in list(r.values())[1:]])
    write('policies',out)
    comparisons=[]
    for tag in ['hidden','uncertain','threshold','within','transfer','continue_token']:
        for ctrl in ['random','fixed256','uncertain','wrong','family','within_conf']:
            if tag==ctrl:continue
            d=result[tag]-result[ctrl];a,b=ci(d)
            comparisons.append(dict(tag=tag,control=ctrl,diff=d.mean(),lo=a,hi=b))
    write('paired',comparisons)
    p=[]
    for i in range(len(v)):
        p.append(dict(id=z['idx'][i],kind=z['kind'][i],early=early[i],late=late[i],delta=diff[i],stop=z['stop'][i],**{'score_'+k:u[i] for k,u in raw.items()},**{'decision_'+k:u[i] for k,u in choices.items()}))
    write('decisions',p)
    by=[]
    for key,order in raw.items():
        for q,idx in enumerate(np.array_split(np.argsort(order,kind='stable'),4)):
            by.append(dict(tag=key,quartile=q+1,n=len(idx),current=early[idx].mean(),late=late[idx].mean(),fixed=(diff[idx]>0).sum(),spoiled=(diff[idx]<0).sum(),delta=diff[idx].mean()))
    write('quartiles',by)
    print('transitions',[(d,(diff==d).sum()) for d in [-1,0,1]],'threshold',thresh)
if __name__=='__main__':main()
