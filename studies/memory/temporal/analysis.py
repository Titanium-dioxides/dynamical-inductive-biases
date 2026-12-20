import hashlib,json,csv,sys
from pathlib import Path
from stories import *
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,rows):
    with open(f+'.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ci(v):
    v=np.asarray(v,dtype=float)
    assert len(v)==12 and np.isfinite(v).all()
    h=2.20098516*v.std(ddof=1)/np.sqrt(12)
    return dict(mean=v.mean(),lo=v.mean()-h,hi=v.mean()+h,positive=int((v>0).sum()))
def main(full):
    spec=json.loads(Path('plan.json').read_text())
    for f,h in spec['hashes'].items():assert sha(f)==h
    seeds=sorted(sum(spec['jobs'],[]))
    assert seeds==list(range(85101,85113))
    folder=Path('runs')
    rows=[];layers=[];groups={};modes=['plain','single','equal','adaptive']
    for seed in seeds:
        y=paired(seed+41612)[4]
        check=json.loads((folder/f'verified_{seed}.json').read_text())
        assert check['plan']==sha('plan.json') and len(check['hashes'])==11
        for f,h in check['hashes'].items():
            if full or 'net_' not in f:assert sha(f)==h
        with np.load(folder/f'train_{seed}.npz') as t:
            assert np.isfinite(t['trace']).all()
            g=t['gates']
            assert np.allclose(g[:,:,2:5].sum(-1),1.)
            assert not g[:5,:,1].any()
            if full:assert hashlib.sha256(corpus(seed,max(spec['ages'])).tobytes()).hexdigest()==str(t['data'])
        for age in spec['ages']:
            if full:
                with np.load(folder/f'net_{seed}_{age}.npz') as ck:
                    ident=hashlib.sha256(b''.join(ck[f'w{i}'].tobytes() for i in range(15))+ck['weights'].tobytes()).hexdigest()
            with np.load(folder/f'scores_{seed}_{age}.npz') as f:z=dict(f)
            assert np.array_equal(y,z['targets']) and z['seed']==seed and z['age']==age
            if full:assert ident==str(z['digest'])
            for l,w in enumerate(z['choices'][3]):
                r=g[:age//256,l]
                assert np.allclose(w,r[-1,2:5])
                eligible=np.flatnonzero(r[:,1])
                layers.append(dict(seed=seed,age=age,layer=l+1,fast=w[0],mid=w[1],slow=w[2],
                        first=(eligible[0]+1)*256 if len(eligible) else 0,updates=len(eligible)))
            pred=z['pred']
            assert pred.shape==(2,7,4,2,256,2) and np.isfinite(z['margin']).all()
            assert np.array_equal(pred[:,:,0,0],pred[:,:,0,1])
            if age<=1024:assert np.array_equal(pred[:,:,2],pred[:,:,3])
            ab=z['ablate']
            if ab.size:
                assert np.array_equal(ab[:,:,0,:,0],ab[:,:,0,:,1])
                assert np.array_equal(ab[:,:,1],pred[:,:,:,::-1])
                assert np.isfinite(z['altmargin']).all()
            for ti,task in enumerate(['order','once']):
                for di,delay in enumerate(z['delays']):
                    for j,mode in enumerate(modes):
                        variants=[('intact',pred[ti,di,j],z['margin'][ti,di,j])]
                        if ab.size:
                            for c,tag in enumerate(z['controls']):
                                variants.append((str(tag),ab[ti,di,c,j],z['altmargin'][ti,di,c,j]))
                        for tag,p,margin in variants:
                            yes=p==y;no=p==y[::-1]
                            scores=dict(acc=yes.mean(),wrong=no.mean(),D=yes.mean()-no.mean(),
                                all4=yes.all(2).all(0).mean(),both_worlds=yes.all(0).mean(),
                                joint_actor=yes.all(2).mean(),gap=margin.mean(dtype=float),
                                pair_pref=(margin>0).mean(),outside=1-yes.mean()-no.mean())
                            if tag=='reset' or mode=='plain':assert scores['D']==0
                            key=(age,task,int(delay),mode,tag)
                            groups.setdefault(key,[]).append(scores)
                            rows.append(dict(seed=seed,age=age,task=task,delay=delay,mode=mode,test=tag,**scores))
    out=[];pairs=[];decision=[]
    for (age,task,delay,mode,tag),group in groups.items():
        info=dict(age=age,task=task,delay=delay,mode=mode,test=tag)
        for k in group[0]:
            v=lambda a,d,m,t:np.array([r[k] for r in groups[(a,task,d,m,t)]])
            x=v(age,delay,mode,tag)
            out.append(dict(**info,metric=k,**ci(x)))
            if mode!='adaptive' or tag!='intact':continue
            contrasts={'absolute':x,'growth':x-v(256,delay,mode,tag),'vs16':x-v(age,16,mode,tag),
                        'single':x-v(age,delay,'single',tag),'equal':x-v(age,delay,'equal',tag)}
            if age==max(spec['ages']):
                for t in ('reset','swap','shuffle','no_fast','no_mid','no_slow','quiet'):
                    contrasts[t]=x-v(age,delay,mode,t)
            for name,d in contrasts.items():
                yrow=dict(age=age,task=task,delay=delay,metric=k,contrast=name,**ci(d))
                pairs.append(yrow)
                if (age,task,delay,k)==(24576,'order',2,'D') and name in ['absolute','growth','vs16','reset','shuffle','single','equal']:
                    decision.append(dict(**yrow,passed=yrow['lo']>0))
    assert len(decision)==7
    save('per_seed',rows);save('layers',layers);save('estimates',out);save('paired',pairs);save('decision',decision)
    for r in decision:print(r)
    print(len(rows),'rows verified')
if __name__=='__main__':main('--full' in sys.argv)
