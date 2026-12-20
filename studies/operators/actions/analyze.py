"""Recompute recorded normal predictions, group the six seeds and summarize interventions."""
import csv,itertools,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
from collections import defaultdict
from statistics import mean
base=Path(__file__).parent
arms=['ema','rotation','shear','reflection','mixed','harmonic','upper','relative']
iso=arms[:5]+['scalar_gate']+arms[6:]
def read(p):
    with (base/p).open() as f:return list(csv.DictReader(f))
def save(p,header,rows):
    with (base/p).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
def ci(v):
    x=np.asarray(v)*100
    assert len(x)==6
    m=x.mean()
    d=x.std(ddof=1)*t.ppf(.975,5)/np.sqrt(6)
    return m,m-d,m+d
def summarize():
    grouped=defaultdict(list)
    def put(task,condition,arm,measure):
        grouped[task,condition,arm].append(float(measure))
    for r in read('probes.csv'):
        put('probe_'+r['task'],r['first'],r['arm'],r['balanced'])
    assert len(read('probes.csv'))==480
    for task in ['lookup','count4','sum4','isolated']:
        order=iso if task=='isolated' else arms
        rows=read('isolated/isolated.csv') if task=='isolated' else sum([read(f'{task}_{s}.csv') for s in range(94101,94107)],[])
        assert len(rows)==dict(lookup=576,count4=768,sum4=768,isolated=384)[task]
        arrays={}
        for r in rows:
            if r.get('steps')=='0':continue
            d=r['kind'] if r['kind']!='sequence' else r['lo']
            put(task,d+'_'+r['mode'],r['arm'],r['accuracy'])
            if r['mode']!='normal':continue
            path=(('isolated/isolate' if task=='isolated' else task)+'_'+r['seed']+'_'+r['kind']+'.npz')
            if path not in arrays:
                with np.load(base/path) as z:
                    k,v,y=z['key'],z['val'],z['target']
                    if task in ('lookup','isolated'):
                        match=k[:,:-1]==k[:,-1:]
                        last=np.where(match,np.arange(match.shape[1]),-1).max(1)
                        assert (last>=0).all() and np.array_equal(v[np.arange(len(k)),last],y.ravel())
                        assert (v[:,-1]==0).all()
                        tables=set(map(tuple,y.reshape(-1,4)))
                        assert len(tables)==64
                        all_tables=np.array(list(itertools.product(range(4),repeat=4)))
                        assert tables==set(map(tuple,all_tables[np.random.default_rng(1962).permutation(256)[192:]]))
                        allowed=np.array(list(itertools.permutations(range(4))))[np.random.default_rng(1963).permutation(24)[18:]]
                        assert set(map(tuple,k[:,-5:-1]))==set(map(tuple,allowed))
                    else:
                        assert np.array_equal(np.cumsum(k if task=='sum4' else k==0,axis=1)%4,y)
                    arrays[path]=z['pred']==y
            a=arrays[path][order.index(r['arm']),:,int(r.get('lo',1))-1:int(r.get('hi',1))]
            assert abs(a.mean()-float(r['accuracy']))<1e-6
    for r in read('balanced_test.csv'):put('balanced',r['mode'],r['arm'],r['accuracy'])
    for r in read('interventions.csv'):
        for col in ['before_true','after_true','after_alternative']:
            put('redirect_'+r['task'],r['lo']+'_'+col,r['arm'],r[col])
    save('summary.csv',['task','condition','arm','mean_percent','lo','hi'],[(*k,*ci(v)) for k,v in grouped.items()])
    for family,condition,first,second in [('isolated','clean_normal','relative','scalar_gate'),('lookup','clean_normal','relative','ema'),('sum4','33_normal','upper','ema'),('count4','33_normal','upper','ema')]:
        print(family,first,second,np.round(ci(np.subtract(grouped[family,condition,first],grouped[family,condition,second])),3))
    print('all normal scores, label reconstruction, unseen tables and orders passed')
if __name__=='__main__':summarize()
