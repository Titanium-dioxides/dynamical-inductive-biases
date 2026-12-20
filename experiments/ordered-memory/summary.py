from model import *
import csv,sys
from scipy.stats import t as tdist
from itertools import product
def test(x):
    x=np.asarray(x,dtype=float)
    n=len(x)
    signs=np.asarray(list(product([-1,1],repeat=n)))
    p=(np.abs(signs@x)>=abs(x.sum())-1e-10).mean()
    m=x.mean()
    ci=x.std(ddof=1)*tdist.ppf(.975,n-1)/np.sqrt(n)
    return dict(mean=m,lo=m-ci,hi=m+ci,p=p,positive=int((x>0).sum()))
def write(path,rows):
    tmp=Path(path+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
def summarize():
    vals={}
    rows=[]
    adaptive=[]
    for s in SEEDS:
        d=Path('runs')/str(s)
        assert (d/'done').read_text()==digest()
        hs=json.loads((d/'history.json').read_text())
        assert len(hs)==TOTAL//WINDOW
        for i,name in enumerate(ARMS):
            active=np.array([e['enabled'][i] for e in hs])
            adaptive.append(dict(seed=s,arm=name,observed_drop=1-sum(e['kept'][i] for e in hs)/sum(e['eligible'] for e in hs),
                                 active_layers=int(active.any(0).sum()),first_update=int((active.any(1).argmax()+1)*WINDOW) if active.any() else -1))
        for t in AGES:
            v=json.loads((d/f'eval_{t}.json').read_text())
            assert v['seed']==s and tuple(v['arms'])==ARMS and v['n']==192
            with np.load(d/f'eval_{t}.npz') as z:
                for kind,delays in [('p',[0,16,32,64,128]),('n',[32])]:
                    for lag in delays:
                        y=np.concatenate([z[kind+str(j)+'_y'] for j in range(3)],axis=1)
                        pred=np.concatenate([z[kind+str(j)+'_'+str(lag)] for j in range(3)],axis=2)
                        direct=((pred==y).mean((1,2,3))-(pred==y[:,:,::-1]).mean((1,2,3)))*100
                        assert np.allclose(direct,v['metrics'][kind+str(lag)])
            for i,name in enumerate(ARMS):
                r={k:a[i] for k,a in v['metrics'].items()}
                r['Y']=(r['p32']+r['p64'])/2
                vals[s,t,name]=r
                rows.append(dict(seed=s,step=t,arm=name,**r))
    def col(t,name,k):
        return np.array([vals[s,t,name][k] for s in SEEDS])
    gates=[]
    for name in ARMS:
        for t in AGES[-2:]:
            for k in ['p32','p64','n32']:
                r=test(col(t,name,k))
                gates.append(dict(arm=name,step=t,condition=k,passed=int(r['mean']>=2 and r['lo']>0 and r['positive']>=9),**r))
    effects=[dict(reference=name,**test(col(TOTAL,'drop05','Y')-col(TOTAL,name,'Y'))) for name in ARMS if name!='drop05']
    prev=0.
    for j,r in enumerate(sorted(effects,key=lambda e:e['p'])):
        prev=max(prev,min(1,r['p']*(len(effects)-j)))
        r['holm']=prev
        r['superior']=int(prev<.05 and r['mean']>=2 and r['lo']>0)
    write('scores.csv',rows)
    write('adaptation.csv',adaptive)
    write('stability.csv',gates)
    write('contrasts.csv',effects)
    results={a:all(r['passed'] for r in gates if r['arm']==a) for a in ARMS}
    record(dict(stable=results,seeds=SEEDS,signature=digest()),Path('final.json'))
    print(results,effects)
if __name__=='__main__':
    assert sys.argv[1:]==['--final']
    summarize()
