"""Exploratory dynamics in equal thirds, computed from saved records. Never feed back to training."""
from report import read,save,values,grouped,avg,interval
import numpy as np
def stage(r):
    return (int(r['step'])-1)//64
def ratio(rows,num,den):
    return values(rows,num).sum()/values(rows,den).sum()
if __name__=='__main__':
    graph=[]
    for prefix,arm in [('', 'dynamic'),('extra_', 'contrast')]:
        rows=[r for r in read(prefix+'graphs') if r['arm']==arm]
        for block in ['attn','ff']:
            for j in range(3):
                subset=[r for r in rows if r['block']==block and stage(r)==j]
                by_seed=[]
                for records in grouped(subset,['seed']).values():
                    commits=[r for r in records if r['committed']=='1']
                    by_seed.append([2*ratio(commits,'pairs','rows'),ratio(commits,'removed','prior'),
                         ratio(records,'next_cos_sum','prior'),ratio(records,'conflict','prior')])
                fraction,change,cos,conflict=np.mean(by_seed,axis=0)
                graph.append(dict(arm=arm,block=block,stage=j+1,fraction=fraction,
                                  replaced=change,prior_cos=cos,prior_conflict=conflict))
                print(arm,block,j+1,*np.round([fraction,change,cos,conflict],4))
    save('stages',graph)
    local=read('local')
    results=[]
    for arm in ['common','contrast']:
        for split in ['train','dev','gen']:
            for j in range(3):
                subset=[r for r in local if r['arm']==arm and r['split']==split and stage(r)==j]
                diff=np.array([avg(values(v,'extra_drop')) for v in grouped(subset,['seed']).values()])
                val,lo,hi=interval(diff)
                results.append(dict(arm=arm,split=split,stage=j+1,additional=val,lo=lo,hi=hi,
                                    positive_seeds=int((diff>0).sum())))
                print(arm,split,j+1,*np.round([val,lo,hi],6),int((diff>0).sum()))
    save('local_stages',results)
