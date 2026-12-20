from report import *
def local_report():
    data=read('local')
    assert len(data)==8*23*6
    summary=[]
    for arm in ('common','contrast'):
        for split in ('train','dev','gen'):
            z=[r for r in data if r['arm']==arm and r['split']==split]
            groups=grouped(z,['seed'])
            assert sorted(len(v) for v in groups.values())==[23]*8
            u=np.array([avg(values(rows,'extra_drop')) for rows in groups.values()])
            val,lo,hi=interval(u)
            base=avg(values(z,'before')-values(z,'independent'))
            summary.append(dict(arm=arm,split=split,independent=base,edited=base+val,
                                additional=val,lo=lo,hi=hi,positive_seeds=int((u>0).sum()),
                                positive_steps=int((values(z,'extra_drop')>0).sum())))
    save('local_summary',summary)
    for z in summary:print(z)
if __name__=='__main__':local_report()
