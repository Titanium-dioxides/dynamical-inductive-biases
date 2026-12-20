"""Recompute raw response scores at every age. Only declare endpoint contrasts on a full queue."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
from scipy.stats import t as student
from itertools import product
from phase import ARMS
from model import AGES,SEEDS,digest

def stats(v):
    n=len(v)
    s=np.array(list(product([-1.,1.],repeat=n)))
    m=v.mean()
    d=student.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n)
    return dict(n=n,mean=float(m),lo=float(m-d),hi=float(m+d),
                p=float((np.abs(s@v)>=abs(v.sum())-1e-10).mean()),wins=int((v>0).sum()))

def write(name,rows):
    tmp=Path(name+'.part')
    with tmp.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
    tmp.replace(name)

def verify(d,t):
    f=d/f'eval_{t}'
    info=json.loads(f.with_suffix('.json').read_text())
    assert info['arms']==list(ARMS) and info['n']==64 and info['seed']==int(d.name)
    v=info['metrics']
    with np.load(f.with_suffix('.npz')) as z:
        for k in ['count8','sum8','count32','sum32','lookup0','lookup']:
            label=z[k+'_label']
            assert np.array_equal(np.bincount(label),np.full(4,64))
            for suffix in ['', '_off','_clear']+(['_query_roll'] if k.startswith('lookup') else []):
                r=k+suffix
                assert np.allclose(100*(z[r]==label).mean(1),v[r])
                truth=z[k+'_options'][np.arange(len(label)),label]
                assert np.allclose(100*(z[r+'_free']==truth).mean(1),v[r+'_free'])
                if k.startswith('lookup'):assert np.allclose(100*(z[r]==(label+1)%4).mean(1),v[r+'_alternate'])
        for task in ('count','sum','clock','parity'):
            for mode in ['native','off']:
                lab=z[task+'_probe_label'][:,32:]
                correct=z[task+'_probe_'+mode][:,:,32:]==lab
                acc=100*np.mean([correct[:,lab==i].mean(1) for i in np.unique(lab)],0)
                assert np.allclose(acc,v[task+'_far'+('_off' if mode=='off' else '')],atol=1e-4)
    return v

def summary(final):
    rows=[];vals={}
    for s in SEEDS:
        d=Path('runs')/str(s)
        if final:assert (d/'done').read_text()==digest()
        for t in AGES:
            if not final and not (d/f'eval_{t}.json').exists():continue
            v=verify(d,t)
            for i,a in enumerate(ARMS):
                vals[s,t,a]={k:x[i] for k,x in v.items()}
                rows.append(dict(seed=s,step=t,arm=a,**vals[s,t,a]))
    if not rows:return
    write('scores.csv' if final else 'partial.csv',rows)
    if not final:return
    def col(a,k,t=AGES[-1]):
        return np.array([vals[s,t,a][k] for s in SEEDS],float)
    comparisons=[]
    for a,k in [('accumulate','count32'),('accumulate','sum32'),('relative','lookup')]:
        for ref in ('chance','ema','off'):
            x=col(a,k)
            delta=x-(25 if ref=='chance' else col('ema',k) if ref=='ema' else col(a,k+'_off'))
            comparisons.append(dict(arm=a,outcome=k,against=ref,**stats(delta)))
    for chance in (True,False):
        group=[r for r in comparisons if (r['against']=='chance')==chance]
        prev=0.
        for i,r in enumerate(sorted(group,key=lambda r:r['p'])):
            prev=max(prev,min(1.,(len(group)-i)*r['p']))
            r['holm']=prev
    write('contrasts.csv',comparisons)
    report={}
    for k in ('count32','sum32','lookup'):
        a='relative' if k=='lookup' else 'accumulate'
        r=[r for r in comparisons if r['outcome']==k]
        report[k]=dict(arm=a,average=float(col(a,k).mean()),stable=bool(r[0]['holm']<.05 and all(
            col(a,k,t).mean()>=30 and (col(a,k,t)>25).sum()>=6 and stats(col(a,k,t)-25)['lo']>0
            for t in AGES[-2:])),advantage=bool(all(x['lo']>0 and x['mean']>=2 and x['holm']<.05 for x in r if x['against']!='chance')))
    Path('final.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':summary('--final' in sys.argv)
