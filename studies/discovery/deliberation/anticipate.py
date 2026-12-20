"""Train on future stop events, using no question answer labels for probe fitting."""
from analysis import *
def train_probe(x,y):
    x=x.astype(float)
    center=x.mean(0)
    f=embed(x,center)
    coefs=np.linalg.solve(f@f.T+.5*np.eye(len(y)),y-y.mean())
    return dict(center=center,weight=f.T@coefs,bias=np.array(y.mean()))
def embed(x,center):
    a=x.astype(float)-center
    return (a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-8)).reshape(len(a),-1)/np.sqrt(x.shape[1])
def predict(x,params):return embed(x,params['center'])@params['weight']+params['bias']
def auc(y,s):
    a=s[y];b=s[~y]
    if not (len(a) and len(b)):return np.nan
    d=a[:,None]-b
    return ((d>0)+.5*(d==0)).mean()
def intervals(y,s):
    rng=np.random.default_rng(702912)
    ix=rng.integers(len(s),size=(2500,len(s)))
    return np.nanquantile([auc(y[i],s[i]) for i in ix],[.025,.975])
def main():
    seen={r['text'].split('\n')[0] for r in bank(0,48)}
    train=[collect(j,seen) for j in [1,2]]
    x=np.concatenate([z['states'][:,4] for z in train])
    t=np.concatenate([z['stop'] for z in train])
    x=x[t>=256]
    y=(t[t>=256]<384).astype(float)
    print('training',len(x),'positive',y.sum())
    params=train_probe(x,y)
    np.savez_compressed('ending_probe.npz',**params)
    del train
    seen.update(r['text'].split('\n')[0] for r in bank(3,96))
    z=collect(4,seen)
    curves(z,'future')
    t=z['stop'];a=z['ok'];out=[];raw=[]
    for j in [3,2]:
        cut=int(z['budgets'][j])
        active=t>=cut
        h=z['states'][active,j]
        closing=t[active]<cut+128
        s=predict(h,params)
        assert np.allclose(s,fit(x,h,y),atol=1e-5)
        scores=dict(probe=s,native=z['features'][active,cut-31:cut+1,0].max(1),confidence=z['conf'][active,j])
        for key,v in scores.items():
            w=take(v).astype(bool)
            dec=active.copy();dec[active]=w
            early=a[dec,j];late=a[dec,-1]
            total=np.where(dec,a[:,j],a[:,-1])
            spent=np.minimum(t,np.where(dec,cut,640))
            l,u=intervals(closing,v)
            r=dict(step=cut,method=key,n=len(v),event=int(closing.sum()),auc=auc(closing,v),lo=l,hi=u,stop_n=int(w.sum()),soon=int(closing[w].sum()),stop_acc=early.mean(),other_acc=a[active,j][~w].mean(),fixed=int((late>early).sum()),spoiled=int((late<early).sum()),full_acc=total.mean(),cost=spent.mean())
            out.append(r)
            print(key,cut,*[round(float(p),5) for p in list(r.values())[2:]])
        q=len(s)//2/len(s)
        pp=q*active
        print('random',np.mean(pp*a[:,j]+(1-pp)*a[:,-1]),np.mean(pp*np.minimum(t,cut)+(1-pp)*np.minimum(t,640)))
        for i,idx in enumerate(np.where(active)[0]):
            raw.append(dict(id=z['idx'][idx],step=cut,end=t[idx],correct=a[idx,j],later=a[idx,-1],**{k:v[i] for k,v in scores.items()}))
    write('future_scores',raw);write('anticipation',out)
if __name__=='__main__':main()
