"""Extra controls. Near-tie count comparisons and per-block state exchanges."""
import test_ops as E
from test_ops import *
import mixed
def tied():
    allseeds=[]
    for s in SEEDS:
        rng=np.random.default_rng(s+781200)
        # Triples are independently permuted, so every prefix ending after
        # a whole triple has identical suffix counts of A, B and X.
        suffix=rng.random((SAMPLES,341,3)).argsort(-1).reshape(SAMPLES,-1)
        x=np.zeros((2,SAMPLES,1024),dtype=np.int8)
        x[1,:,0]=1;x[:,:,1:]=suffix
        allseeds.append(x.reshape(2*SAMPLES,1024))
    return np.stack(allseeds)
@torch.no_grad()
def go(which):
    if which=='mixtures':
        mixed.setup()
        E.root=mixed.ops.root;E.STEPS=mixed.ops.STEPS;E.table=mixed.mixed_table
    while not (E.root/f'net_{E.STEPS}.npz').exists():time.sleep(3)
    p,g0=E.loadnet(E.STEPS)
    h,a,v,raw=front(p,base_tokens(device))
    A,b=E.table(getg(raw,g0))
    lens=[16,31,64,127,256,511,1024]
    seq=tied()
    y=truths(seq)[:,:,[n-1 for n in lens],0]
    assert y[:,:SAMPLES].all() and not y[:,SAMPLES:].any()
    x=torch.as_tensor(np.repeat(seq,C,0),device=device,dtype=torch.long)
    score=lambda z:decisions(read(p,h,a,v,z))
    z=init_state(A)[:,None].expand(M,2*SAMPLES,-1,-1)
    preds=[];perblock=[]
    for i in range(1024):
        z=apply(A,b,z,x[:,:,i])
        if i+1 in lens:
            preds.append(score(z)[:,:,0].cpu().numpy().astype(np.int8))
            if which=='mixtures' and i+1==256:
                for j in range(3):
                    v1=z.clone()
                    v1[:,:,j*16:(j+1)*16]=z.roll(SAMPLES,1)[:,:,j*16:(j+1)*16]
                    perblock.append(score(v1)[:,:,0].cpu().numpy().astype(np.int8))
    out=dict(lengths=lens,pred=np.stack(preds,1))
    if which=='mixtures':
        out['tie_swap']=np.stack(perblock,1)
        # AB/BA pairs from ordinary evaluation, now exchange just one of the three blocks.
        x=E.scenes()[:,SAMPLES:,:256]
        x=torch.tensor(np.repeat(x,C,0),device=device,dtype=torch.long)
        z=init_state(A)[:,None].expand(M,2*SAMPLES,-1,-1)
        for i in range(256):z=apply(A,b,z,x[:,:,i])
        orig=score(z)
        with np.load(E.root/f'eval_{E.STEPS}.npz') as ev:
            assert np.array_equal(ev['base'][:,4,SAMPLES:],orig.cpu().numpy())
        combos=[]
        for j in range(3):
            v1=z.clone()
            v1[:,:,j*16:(j+1)*16]=z.roll(SAMPLES,1)[:,:,j*16:(j+1)*16]
            combos.append(score(v1)[:,:,3].cpu().numpy().astype(np.int8))
        out['order_swap']=np.stack(combos,1)
        # Different intervention on random scenes. Replace one block by the
        # corresponding state of another scene at the same length.
        x=E.scenes()[:,:SAMPLES,:256]
        x=torch.tensor(np.repeat(x,C,0),device=device,dtype=torch.long)
        z=init_state(A)[:,None].expand(M,SAMPLES,-1,-1)
        for i in range(256):z=apply(A,b,z,x[:,:,i])
        combos=[]
        for j in range(3):
            v1=z.clone()
            v1[:,:,j*16:(j+1)*16]=z.roll(1,1)[:,:,j*16:(j+1)*16]
            combos.append(score(v1).cpu().numpy().astype(np.int8))
        out['random_swap']=np.stack(combos,1)
    np.savez_compressed(E.root/'challenge.npz',**out)
    print('complete',which,flush=True)
if __name__=='__main__':
    for which,step in [('runs',4096),('mixtures',1536)]:
        while not (Path(which)/str(PART)/f'eval_{step}.npz').exists():time.sleep(3)
        go(which)
