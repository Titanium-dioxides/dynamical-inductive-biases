from analysis import *
def main():
    seen={r['text'].split('\n')[0] for r in bank(0,48)}
    d=collect(1,seen);z=collect(2,seen)
    y=d['ok'][:,5]-d['ok'][:,3]
    diff=z['ok'][:,5]-z['ok'][:,3]
    score=[]
    for j in range(4):
        s=fit(d['states'][:,j],z['states'][:,j],y)
        b=take(s)
        w=np.zeros_like(b);weighted=np.zeros_like(b)
        for k in sorted(set(z['kind'])):
            mask=z['kind']==k
            w[mask]=take(s[mask]);weighted[mask]=int(mask.sum()//2)/mask.sum()
        score.append(dict(t=d['budgets'][j],acc=(z['ok'][:,3]+b*diff).mean(),within=(z['ok'][:,3]+w*diff).mean(),matched_random=(z['ok'][:,3]+weighted*diff).mean(),fixed=(b*(diff>0)).sum(),spoiled=(b*(diff<0)).sum()))
    write('when',score);print(score)
    u=collect(3,seen)
    curves(u,'extended')
    t=u['stop']
    print('n',len(t),'natural',sum(t<1024),'median (capped)',np.median(np.minimum(1024,t)))
    rows=[]
    for j,cut in enumerate(u['budgets'][:-1]):
        live=t>=cut
        if not live.any():continue
        a=u['ok'][live,j];b=u['ok'][live,-1]
        for k in ['all','closing','ongoing']:
            ix={'all':np.ones(len(a),bool),'closing':t[live]<cut+128,'ongoing':t[live]>=cut+128}[k]
            if ix.sum():
                row=dict(cut=cut,subset=k,n=int(ix.sum()),early=a[ix].mean(),final=b[ix].mean(),fixed=int((b[ix]>a[ix]).sum()),spoiled=int((b[ix]<a[ix]).sum()))
                rows.append(row)
                if cut in [256,384,512]:print(row)
    write('natural_stop',rows)
    s=fit(d['states'][:,3],u['states'][:,1],y)
    p=take(s)
    result=[]
    for j in [3,8]:
        a=u['ok'][:,1];b=u['ok'][:,j]
        for name,choice in [('stop',np.zeros(len(a))),('all',np.ones(len(a))),('hidden',p),('uncertain',take(1-u['conf'][:,1])),('random',np.full(len(a),p.mean()))]:
            row=dict(to=u['budgets'][j],method=name,acc=np.mean(a+(b-a)*choice),cost=np.mean(np.minimum(t,128)+(np.minimum(t,u['budgets'][j])-np.minimum(t,128))*choice))
            result.append(row)
    write('extended_policy',result)
if __name__=='__main__':main()
