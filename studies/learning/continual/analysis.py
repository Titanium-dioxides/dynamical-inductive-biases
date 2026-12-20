from metrics import *
def compare(rows,prefix,models,baselines):
    results=[]
    for tag in models:
        for other in baselines:
            if tag==other:continue
            for k in list(rows[0])[2:]:
                def values(method):
                    a=sorted((r['seed'],r[k]) for r in rows if r['tag']==method)
                    assert len(a)==len(set(s for s,_ in a))==16
                    return np.array([x[1] for x in a])
                ref=values(other);d=values(tag)-ref
                if other=='yoked':d=d.reshape(4,2,2).mean(1).flatten()
                mean,lo,hi=ci(d)
                results.append(dict(method=tag,control=other,metric=k,n=len(d),mean=mean,lo=lo,hi=hi,lower=int((d<0).sum()),pct=100*mean/max(1e-8,ref.mean())))
                if k=='joint':print(prefix,tag,other,np.round([mean,lo,hi],5))
    write(prefix+'_pairs',results)
def confirm():
    lock=load('frozen.json')
    for p,h in lock['hashes'].items():assert sha(p)==h,p
    jobs=sum(lock['jobs'],[])
    assert len(jobs)==112
    for s,tag in jobs:
        r=load(f'val_{s}_{tag}.json')
        a=load(f'val_{s}_up_high.json')
        assert r['lock']==sha('frozen.json') and (r['seed'],r['tag'])==(s,tag)
        assert r['lens']==a['lens'] and r['perms']==a['perms'] and r['params']==a['params']
        assert np.allclose(r['rows'][0][2],a['rows'][0][2])
        g=np.array(r['coupling']);c=np.array(r['signal'])
        if tag=='up_high':assert np.allclose(g,.25+.75*np.clip((c-.16)/.20,0,1),atol=1e-6)
        if tag=='matched':assert np.allclose(g,np.mean(a['coupling']))
        if tag=='yoked':assert np.allclose(g,load(f'val_{52001+((s-52001)^2)}_up_high.json')['coupling'])
        if tag in ['base','prev','half']:assert np.allclose(g,dict(base=1.,prev=.7374,half=.5)[tag])
    rows=collect('val')
    assert len(rows)==112
    summarize('val',rows)
    compare(rows,'val',['up_high','down_rise'],['base','prev','half','matched','yoked'])
def forks():
    rows=[]
    for s in range(53001,53017):
        o=load(f'fork_{s}.json')
        for f,v in o['code'].items():assert sha(f)==v
        assert len(o['logs'])==42 and o['seed']==s
        for j in range(1,8):
            ls={r['tag']:r for r in o['logs'] if r['j']==j}
            assert np.array_equal(ls['ref']['trace'],ls['prev']['trace'])
            for tag,r in ls.items():
                if tag=='ref':continue
                assert r['trace'][0]==ls['prev']['trace'][0]
                a=np.array(r['trace'])
                if tag in ['up_high','down_rise']:
                    assert abs(ls['ref']['signals'][0][0]-r['signals'][0][0])<1.e-6
                def auc(x):return np.dot([4,4,8,16],(x[1:]+x[:-1])*.5)/32
                new=a[:,j];old=a[:,:j].mean(1)
                x,y=auc(new[:,0]),auc(old[:,0])
                rows.append(dict(seed=s,tag=tag,change=j,joint=(x+y)/2,new=x,old=y,newacc=auc(new[:,1]),oldacc=auc(old[:,1]),new32=new[-1,1],old32=old[-1,1],signal=ls['ref']['signals'][0][0]))
    write('fork_episodes',rows)
    for name,ids in [('local',range(1,8)),('early',range(1,3)),('late',range(5,8))]:
        by=[]
        for s in range(53001,53017):
            for tag in ['base','prev','half','up_high','down_rise']:
                z=[r for r in rows if r['seed']==s and r['tag']==tag and r['change'] in ids]
                assert len(z)==len(ids)
                by.append(dict(seed=s,tag=tag,**{k:np.mean([r[k] for r in z]) for k in list(rows[0])[3:]}))
        summarize(name,by)
        compare(by,name,['up_high','down_rise','half'],['base','prev','half'])
if __name__=='__main__':confirm();forks()
