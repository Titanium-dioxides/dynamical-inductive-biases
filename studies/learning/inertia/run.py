from train import *
tags=['zero','fast','medium','multi','flat','shuffle','reverse']
def freeze():
    assert not Path('lock.json').exists()
    jobs=[[],[]]
    for i in range(12):
        seed=80101+i
        ls=[[seed,o,t] for o in ['local','mixed'] for t in tags]
        random.Random(seed*17).shuffle(ls)
        jobs[i%2].extend(ls)
    write('lock.json',dict(hashes={f:sha(f) for f in ['clusters.json','protocol.md','train.py','streams.py','inertia.py','run.py','prepare.py']},jobs=jobs))
def run(worker):
    plan=read('lock.json')
    for f,h in plan['hashes'].items():assert sha(f)==h
    for f,h in read('clusters.json')['hashes'].items():assert sha(root/f)==h
    t0=clock()
    for i,(s,o,t) in enumerate(plan['jobs'][worker]):
        path=Path(f'run_{s}_{o}_{t}.npz')
        if not path.exists():
            a=trial(s,o,t)
            assert a['norm_error']<2e-5
            np.savez_compressed(path,**a,lock=sha('lock.json'))
            del a
            clean()
        print(i+1,path,round(clock()-t0,1),flush=True)
    print('complete',worker)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(int(sys.argv[1]))
