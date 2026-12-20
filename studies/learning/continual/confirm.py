from run import *
def plan():
    jobs=[]
    for worker in [0,1]:
        order=[]
        for start in range(52001+worker,52017,4):
            pair=[start,start+2]
            primary=[(s,t) for s in pair for t in ('up_high','down_rise','half','prev','base')]
            extra=[(s,t) for s in pair for t in ('matched','yoked')]
            rng=random.Random(start)
            rng.shuffle(primary);rng.shuffle(extra)
            order.extend(primary+extra)
        jobs.append(order)
    assert not Path('frozen.json').exists()
    dump('frozen.json',dict(jobs=jobs,hashes={p:sha(p) for p in ['confirm.md','confirm.py','stream.py','control.py','run.py','metrics.py','layer.py','obs_stats.py']}))
def main(worker):
    f=load('frozen.json')
    for p,h in f['hashes'].items():assert sha(p)==h
    ts=clock()
    for k,(seed,tag) in enumerate(f['jobs'][worker]):
        name=f'val_{seed}_{tag}.json'
        if not Path(name).exists():
            ext=None
            if tag in ('matched','yoked'):
                donor=seed if tag=='matched' else 52001+((seed-52001)^2)
                ext=load(f'val_{donor}_up_high.json')['coupling']
                if tag=='matched':ext=[float(np.mean(ext))]*len(ext)
            r=run(seed,tag,ext)
            r['lock']=sha('frozen.json')
            dump(name,r)
            cleanup()
        print(k+1,name,round(clock()-ts,2),flush=True)
    print('complete',worker)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:main(int(sys.argv[1]))
