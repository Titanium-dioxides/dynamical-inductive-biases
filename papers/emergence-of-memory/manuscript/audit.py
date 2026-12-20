"""Verify matching field values and recompute the paired decisions from archived outputs."""
from pathlib import Path
import numpy as np
import json,csv
root=Path(__file__).resolve().parent
for name in ('ordered','extension'):
    with (root/'data'/(name+'.csv')).open() as f:
        rows={(int(r['seed']),int(r['step']),r['arm']): r for r in csv.DictReader(f)}
    seen=set()
    for path in sorted((root/'raw'/name).glob('*/eval_*.json')):
        info=json.loads(path.read_text())
        seed=int(path.parent.name)
        assert seed==info['seed'] and info['n']==192
        step=int(path.stem.split('_')[1])
        keys=[(seed,step,arm) for arm in info['arms']]
        seen.update(keys)
        def check(col,value):
            np.testing.assert_allclose([float(rows[k][col]) for k in keys],value,rtol=2e-6,atol=1e-7)
        for col,v in info['metrics'].items():
            check(col,v)
        with np.load(path.with_suffix('.npz')) as z:
            check('slow',z['w'][:,:,2].mean(1))
            for kind in ['p0','p16','p32','p64','p128','n32']:
                q=[kind[0]+str(j) for j in range(3)]
                y=np.concatenate([z[k+'_y'] for k in q],1)
                p=np.concatenate([z[k+'_'+kind[1:]] for k in q],2)
                assert np.array_equal(y[0],y[1,:,::-1])
                hit=p==y
                reverse=p==y[:,:,::-1]
                check(kind,100*(hit.mean((1,2,3))-reverse.mean((1,2,3))))
                check(kind+'_dual_n',hit.all(1).sum((1,2)))
                check(kind+'_changed_n',(p[:,0]!=p[:,1]).sum((1,2)))
                if kind=='p0': check('all_four_n',hit.all((1,3)).sum(1))
    assert seen==set(rows)
    print(name,len(seen),'rows verified')
