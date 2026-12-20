from analyze import *
def run():
    records=[];means=[];pairs=[]
    for s in range(80601,80617):
        a=read('counter_%s.json'%s)
        for f,h in a['hashes'].items():assert h==sha(f)
        r=a['rows']
        assert len(r)==24
        for j in range(0,24,3):
            y=r[j]['topic']
            for e in r[j:j+3]:
                assert e['proposal']==r[j]['proposal'] and e['first']==r[j]['first'] and e['topic']==y
                out=dict(seed=s,topic=y,tag=e['tag'],gate=e['gate'])
                for h in [1,8]:
                    d=np.asarray(e['after'+str(h)])-np.asarray(e['initial'])
                    out['topic'+str(h)]=d[y]
                    out['others'+str(h)]=np.delete(d,y).mean()
                x=bits(np.array(e['top']))
                out['overlap_same']=overlap(x,bits(np.array(r[j]['top'])))
                out['overlap_zero']=overlap(x,bits(np.array(r[j+2]['top'])))
                records.append(out)
    save('counter_points',records)
    for tag in ['zero','same','other']:
        rr=[r for r in records if r['tag']==tag]
        means.append(dict(tag=tag,**{k:np.mean([r[k] for r in rr]) for k in list(rr[0])[3:]}))
        print(means[-1])
    for ref in ['zero','other']:
        for k in list(means[0])[1:]:
            diff=np.array([r[k] for r in records if r['tag']=='same'])-np.array([r[k] for r in records if r['tag']==ref])
            r=dict(control=ref,metric=k,**ci(diff.reshape(16,8).mean(1)))
            pairs.append(r)
            if k in ['topic8','topic1','gate']:print(r)
    save('counter_means',means);save('counter_pairs',pairs)
    a=read('timing.json');out=[]
    for tag in ['plain','multi','agree','velocity']:
        v=[r['seconds'] for r in a if r['tag']==tag]
        assert len(v)==6
        if tag=='plain':base=np.median(v)
        out.append(dict(tag=tag,median=np.median(v),overhead=100*(np.median(v)/base-1)))
    save('timings',out);print(out)
if __name__=='__main__':run()
