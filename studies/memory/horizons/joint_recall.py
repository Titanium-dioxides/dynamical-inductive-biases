"""Post hoc paired answers, both people in one history. Run beside runs/."""
from summarize import *

rows=[]
for seed in SEEDS:
    for src in ['content','stress']:
        with np.load(folder/(f'content_{seed}_49152.npz' if src=='content' else f'stress_{seed}.npz')) as f:
            if src=='content':
                cases=[('random',d,f['pred'][j][:,[0,2]]) for j,d in enumerate([0,2,8,16,32])]
                y=f['target'][[0,2]]
            else:
                cases=[(name,d,f['test'][i,j]) for i,name in enumerate(['distinct','overlap']) for j,d in enumerate([4,8,16,32])]
                y=f['target']
        assert (y[:,:,0]!=y[:,:,1]).all()
        for name,d,p in cases:
            for mi,m in enumerate(METHODS):
                for ki,k in enumerate(KINDS):
                    ix=slice(ki*COUNT,(ki+1)*COUNT)
                    q=p[mi,:,ix]
                    target=y[:,ix]
                    same=q[...,0]==q[...,1]
                    correct=(q==target)
                    related=(q[...,None]==target[:,:,None,:]).any(-1)
                    both=correct.all(-1)
                    reversed_pair=(q==target[:,:,::-1]).all(-1)
                    assert np.array_equal((~same)&related.all(-1),both|reversed_pair)
                    rows.append(dict(seed=seed,condition=name,delay=d,method=m,kind=k,
                      related=related.mean(),single=correct.mean(),same=same.mean(),
                      same_related=(same&related.all(-1)).mean(),distinct_related=(both|reversed_pair).mean(),
                      joint=both.mean(),reversed_pair=reversed_pair.mean()))
summarize('joint_recall',rows,['condition','delay','method','kind'],list(rows[0])[5:])
