from pathlib import Path
import numpy as np,json,hashlib
root=Path('.')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(f,r):
    p=Path(f);temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(r,allow_nan=False))
    temp.replace(p)
def read(f):return json.loads(Path(f).read_text())
B=8;T=64;N=512;W=192;H=32
def streams(seed,order):
    src=read('clusters.json')
    lens=np.load(root/'train_lens.npy')
    docs=np.split(np.load(root/'train.npy'),lens.cumsum()[:-1])
    def windows(ids):
        return np.concatenate([np.lib.stride_tricks.sliding_window_view(docs[i],T+1)[::T] for i in ids])
    rng=np.random.default_rng(seed+2313)
    monitor=[];terminal=[];pools=[]
    for r in src['selected']:
        tr=windows(r['train'])
        n=(W+N)*B//8
        assert len(tr)>=n
        pools.append(tr[rng.permutation(len(tr))[:n]])
        valid=r['valid'];half=len(valid)//2
        # The final and monitoring documents are disjoint.
        for ids,out,k in [(valid[:half],monitor,16),(valid[half:],terminal,32)]:
            a=windows(ids)
            assert len(a)>=k
            out.append(a[np.random.default_rng(7157+r['k']).permutation(len(a))[:k]])
    pools=np.stack(pools)
    # warm-up includes one window from each of the eight themes in every batch
    warm=pools[:,:W].transpose(1,0,2)
    theme=rng.permutation(8)
    batches=np.concatenate([pools[i,W+j*H*B:W+(j+1)*H*B].reshape(H,B,T+1) for j in range(2) for i in theme])
    labels=np.repeat(np.tile(theme,2),H)
    if order=='mixed':
        ix=rng.permutation(N)
        batches=batches[ix];labels=labels[ix]
    else:assert order=='local'
    return np.concatenate([warm,batches]),np.stack(monitor),np.stack(terminal),labels
