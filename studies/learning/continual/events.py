from obs_stats import *
def events():
    rows=[];out=[]
    for s in range(51001,51009):
        o=load(f'obs_{s}.json')
        f=load(f'alias_{s}.json')
        assert f['diff']==0 and f['code']==sha('alias_probe.py')
        for r in o['rows'][7:]+f['rows']:
            j=r['rule'];c=np.array(r['c']);mis=np.array(r['mis'])
            idx=np.arange(8)//2;i,k=np.where(idx[:,None]>idx[None,:])
            m=np.array(r['metrics'])
            pos='end' if r['t']==o['lens'][j] else str(r['t'])
            rows.append(dict(seed=s,change=j,branch=r['branch'],t=pos,steps=r['t'],C=c[0,i,k].mean(),oldC=c[1,i,k].mean(),otherC=c[2,i,k].mean(),mis=mis[0,i,k].mean(),acc=m[j,1],ret=m[:j,1].mean()))
    write('events',rows)
    for sl,ids in [('source',range(51001,51005)),('replication',range(51005,51009)),('pooled',range(51001,51009))]:
        for part,js in [('all',range(1,8)),('first2',range(1,3)),('middle2',range(3,5)),('last3',range(5,8))]:
            def get(tag,k):
                return np.array([r[k] for r in rows if r['branch']==tag and r['seed'] in ids and r['change'] in js]).reshape(len(ids),len(js),7)
            a=get('new','C')
            for tag in ['new','alias','stay']:
                x=get(tag,'C')
                assert abs(x[:,:,0]-a[:,:,0]).max()<1e-6
                v=(a-x)[:,:,3] if tag!='new' else a[:,:,3]-a[:,:,0]
                d=(a-x)[:,:,3]-(a-x)[:,:,6] if tag!='new' else a[:,:,3]-a[:,:,6]
                r=dict(split=sl,part=part,branch=tag,n=v.size,rise_fall=int(((x[:,:,3]>x[:,:,0])&(x[:,:,3]>x[:,:,6])).sum()),**{f't{t}':val for t,val in zip(times,x.mean((0,1)))})
                for k,arr in [('rise',v),('fall',d)]:
                    for col,val in zip(['mean','lo','hi'],ci(arr.mean(1))):r[k+'_'+col]=val
                out.append(r)
                if sl!='source' and part!='middle2':print(sl,part,tag,r['rise_fall'],np.round(x.mean((0,1))[[0,3,6]],4),np.round(ci(v.mean(1)),4))
    write('events_summary',out)
if __name__=='__main__':events()
