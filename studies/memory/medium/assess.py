"""Run frozen tests after each seed. Files are atomic and restartable."""
from evaluate import *
from probe import probe
def run(seed,tag,small=False):
    d=Path('smoke' if small else 'runs')/str(seed)
    path=d/'eval';path.mkdir(exist_ok=True)
    if tag=='main':
        pre,reset,last=(160,192,256) if small else (90112,98304,131072)
        ages=[pre,reset,last] if small else AGES
        probes=[pre,reset,last] if small else [32768,65536,pre,reset,last]
    else:
        pre,reset,last=(224,256,320) if small else (155648,163840,196608)
        ages=[pre,reset,last] if small else [98304,114688,131072,147456,pre,reset,164864,167936,180224,last]
        probes=[pre,reset,last] if small else [131072,pre,reset,last]
    for age in ages:
        f=load(d,tag,age)
        assert f['seed']==seed and f['step']==age
        assert all(torch.isfinite(x).all() for x in f['params'])
        assert sum(x[0].numel() for x in f['params'])==3953664
        w=f['w']
        if age>=reset or age<=16384 and not small:assert torch.equal(w,torch.full_like(w,1/3))
        if tag=='main' and f['alpha']==1:
            assert torch.equal(w[3],w[0].flip(0)) and torch.equal(w[0],w[4])
        dest=path/f'{tag}_{age}_weights.npz'
        if not dest.exists():write(dest,w=w.numpy(),arms=f['arms'])
        tests=[('native','paired')]
        if age in (pre,reset,last):tests.append(('native','natural'))
        if age==pre:tests.extend([('equal','paired'),('equal','natural')])
        if age==last:tests.extend([('native','clean'),('native','stagger')])
        for mode,kind in tests:
            dest=path/f'{tag}_{age}_{mode}_{kind}.npz'
            if not dest.exists():evaluate(f,mode,kind,dest,small)
        if age==pre:
            with np.load(path/f'{tag}_{age}_native_paired.npz') as x,np.load(path/f'{tag}_{age}_equal_paired.npz') as y:
                assert np.array_equal(x['pred'][1],y['pred'][1])
        if age in probes and not (path/f'{tag}_{age}_probe.npz').exists():probe(f,tag,path,small)
    if tag=='main':
        from clocktask import clock_test
        clock_test(load(d,tag,pre),path,small)
    print('assessment complete',seed,tag,torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
    run(int(sys.argv[1]),'main' if sys.argv[2]=='standard' else 'long','smoke' in sys.argv)
