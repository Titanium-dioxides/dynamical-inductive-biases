"""Post-hoc tests. Include the seven reference conditions in the seed table."""
from report import *
lock=load('timing_lock.json')
for path,h in lock['hashes'].items():assert sha(path)==h
jobs=sum(lock['jobs'],[])
assert len(set(map(tuple,jobs)))==len(jobs)==24
tags=['base','constant','uniform','extracted','permuted','fixed','backwards','peak_matrix','peak_scalar','two_means']
rows=[];pairs=[]
for s in range(40101,40109):
    for tag in tags:
        extra=[s,tag] in jobs
        r=load(f'{"tm" if extra else "cf"}_{s}_{tag}.json')
        assert r['lock']==sha('timing_lock.json' if extra else 'confirm_lock.json')
        assert r['seed']==s and r['tag']==tag and r['params']==811904
        a=np.array(r['points'])
        if tag=='base':base=a
        assert a.shape==(38,4) and np.array_equal(a[:,0],base[:,0]) and abs(a[0,1]-base[0,1])<1e-6
        area=np.diff(a[:,0])*(a[:-1,1]+a[1:,1])/2048
        assert abs(area.sum()-r['auc'])<1.e-8
        early=area[a[1:,0]<=128].sum()
        rows.append(dict(seed=s,tag=tag,auc=r['auc'],early=early,late=r['auc']-early,acc80=a[10,2],
                         first90=next((p[0] for p in a if p[2]>=.9),1024),accuracy=r['terminal'][1],
                         wrong=r['controls'][1],swapped=r['controls'][2]))
def get(tag,k):return np.array([r[k] for r in rows if r['tag']==tag])
for tag in tags:
    print(tag,*[round(float(get(tag,k).mean()),7) for k in list(rows[0])[2:]])
for tag,other in [('extracted','base'),('extracted','peak_matrix'),('uniform','peak_scalar'),('extracted','peak_scalar'),('extracted','two_means'),('peak_scalar','base'),('peak_scalar','peak_matrix')]:
    for k in list(rows[0])[2:]:
        diff=get(tag,k)-get(other,k)
        row=dict(method=tag,control=other,metric=k,**desc(diff))
        pairs.append(row)
        if k=='auc':print(row)
write('timing_seeds',rows);write('timing_pairs',pairs)
