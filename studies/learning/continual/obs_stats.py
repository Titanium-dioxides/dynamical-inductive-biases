from pathlib import Path
import numpy as np,json,csv,hashlib
def load(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,rows):
    with open(f+'.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ci(x):
    x=np.array(x);n=len(x)
    h=x.std(ddof=1)/np.sqrt(n)*{4:3.182446,8:2.364624,12:2.200985,16:2.13145}[n]
    return [float(x.mean()),float(x.mean()-h),float(x.mean()+h)]
def data(seeds):
    masks=np.arange(8);a,b=np.where(masks[:,None]//2>masks[None,:]//2)
    typ=(a%2+b%2)
    out=[]
    for s in seeds:
        o=load(f'obs_{s}.json')
        assert o['code']==sha('stream.py') and o['observe']==sha('observe.py')
        assert len(o['rows'])==105
        z=[]
        for r in o['rows'][7:]:
            j=r['rule']
            m=np.array(r['metrics'])
            c=np.array(r['c'])[:,a,b];d=np.array(r['mis'])[:,a,b]
            z.append(np.column_stack([c.mean(-1),*[c[:,typ==t].mean(-1) for t in range(3)],d.mean(-1),m[[j,j-1,(j+1)%8]],np.repeat(m[:j,1].mean(),3)]))
        out.append(np.array(z).reshape(7,2,7,3,8))
    out=np.array(out)
    assert np.max(abs(out[:,:,0,0]-out[:,:,1,0]))<1e-6
    return out
names=['all','att','mixed','ff','mismatch','nll','acc','retention']
times=['0','4','8','16','32','64','end']
if __name__=='__main__':
    rows=[]
    for k in [1,5]:
        x=data(range(51000+k,51004+k))
        y=x.mean((0,1))
        for p in range(3):
            print(k,p)
            for branch in range(2):
                print(['stay','new'][branch],np.round(y[branch,:,p,:].T,3))
                for t in range(7):
                    rows.append(dict(split=k,panel=p,branch=['stay','new'][branch],t=times[t],**dict(zip(names,y[branch,t,p]))))
    write('observation',rows)
