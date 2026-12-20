"""Secondary descriptive checks on the eight matched seeds and fresh endpoint arrays."""
from statistics_run import read,write,test,ARMS,PRIMARY
from pathlib import Path
import numpy as np
import csv
def table(file,cols,**q):
    rs=[r for r in read(file+'.csv') if all(str(v)==r[k] for k,v in q.items())]
    return np.array([[float(r[k]) for k in cols.split()] for r in rs])
def profile(tag):
    return table('layers','L1 L2 L3 L4 L5 L6',tag=tag,step=90112 if tag=='main' else 155648)
def scores(tag,arm,cols='Y'):
    return table('scores',cols,tag=tag,step=131072 if tag=='main' else 196608,
                 mode='native',kind='paired',arm=arm)
def main():
    out=[]
    for tag,n,step in [('main',16,131072),('long',8,196608)]:
        for i in range(n):
            seed=94101+i
            d=Path('runs')/str(seed)
            with np.load(d/'eval'/f'{tag}_{step}_native_paired.npz') as f:
                y=f['label']
                pred=f['pred']
                delays=f['ds'].tolist()
                ix=[delays.index(k) for k in PRIMARY]
                for j,arm in enumerate(f['arms']):
                    v=pred[j,ix]
                    score=100*((v==y).sum()-(v==y[::-1]).sum())/v.size
                    assert np.isclose(score,scores(tag,arm)[i,0])
                    diff=(pred[j,:,0]!=pred[j,:,1]).mean((1,2))
                    out.append(dict(seed=seed,tag=tag,arm=arm,Y=score,
                        diff0=diff[0],diff_primary=diff[ix].mean(),diff32=diff[delays.index(32)]))
            with np.load(d/'eval'/f'{tag}_{90112 if tag=="main" else 155648}_weights.npz') as f:
                assert np.allclose(f['w'][0,:,2],profile(tag)[i],atol=1e-6)
            with np.load(d/'eval'/f'{tag}_{step}_weights.npz') as f:
                assert np.allclose(f['w'],1/3)
    write('history_sensitivity.csv',out)
    x=profile('main')[:8]
    y=profile('long')
    z=table('reference/adaptive','slow',step=90112).reshape(8,3)
    measures=[]
    for name,u,v in [('scale_sd',x.std(1),z.std(1)),('duration_sd',y.std(1),x.std(1))]:
        measures.append(dict(contrast=name,left=u.mean(),right=v.mean(),**test(u-v)))
    for arm in ('A','E'):
        u=scores('long',arm)[:,0];v=scores('main',arm)[:8,0]
        measures.append(dict(contrast='duration_'+arm,left=u.mean(),right=v.mean(),**test(u-v)))
    for task in ('clock16','count4','parity'):
        for name in ('E','noROT','noREF','noSHE'):
            for split in ['early','late']:
                u=100*table('clocks',split,condition='F',task=task)[:,0]
                v=100*table('clocks',split,condition=name,task=task)[:,0]
                measures.append(dict(contrast=task+'_'+split+'_F-'+name,left=u.mean(),right=v.mean(),**test(u-v)))
    write('secondary.csv',measures)
    print('verified endpoint scores, mixture weights and common readout',len(out))
if __name__=='__main__':main()
