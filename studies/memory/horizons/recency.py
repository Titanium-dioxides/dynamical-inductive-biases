"""Compare matched identities by actual offset and estimate a name-blind baseline."""
from summarize import *

def build():
    lagged=[];base=[]
    for s in SEEDS:
        x,k,lag,old=natural(s)
        prev=np.full((len(x),3),-1)
        guess=np.full_like(old,-1)
        for j in range(S):
            ix=np.arange(len(x)),k[:,j]
            guess[:,j]=prev[ix]
            prev[ix]=x[:,j,3]
        for i,name in enumerate(KINDS):
            yes=(k==i)&(old>=0)
            base.append(dict(seed=s,kind=name,last=(guess[yes]==old[yes]).mean(),
                            nxt=(guess[yes]==x[:,:,3][yes]).mean()))
        for age in (24576,49152):
            with np.load(f'runs/assoc_{s}_{age}.npz') as z:
                pred=z['guess'][0]
                y=z['y']
                delay=np.stack([z['lag'],z['lag'][:,::-1]])
                assert (delay>=0).all()
                right=pred==y
                other=pred==y[::-1]
                for i,name in enumerate(KINDS):
                    ix=slice(i*COUNT,(i+1)*COUNT)
                    offset=delay[:,ix]
                    for bucket,l,h in [('0-1',0,2),('2-3',2,4),('4-7',4,8),('8+',8,64)]:
                        mask=(offset>=l)&(offset<h)
                        for mi,m in enumerate(METHODS):
                            hit=right[mi,:,ix][mask].mean()
                            alt=other[mi,:,ix][mask].mean()
                            lagged.append(dict(seed=s,age=age,method=m,kind=name,bucket=bucket,count=mask.sum(),
                                          acc=hit,wrong=alt,D=hit-alt))
    summarize('recency',lagged,['age','method','kind','bucket'],['acc','wrong','D'])
    summarize('blind',base,['kind'],['last','nxt'])
if __name__=='__main__':build()
