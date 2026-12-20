"""Check the archived run and exact prediction identities on CPU."""
from pathlib import Path
import numpy as np,hashlib
def run():
    for f in ['train.sha256','source.sha256','data.sha256']:
        rows=Path(f).read_text().splitlines()
        for row in rows:
            sha,fn=row.split()
            assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==sha,fn
        print(f,len(rows),'files verified')
    for i in range(3):
        with np.load(Path('runs')/str(i)/'eval_0.npz') as init:
            g=init['initial']
            assert np.array_equal(g,np.broadcast_to(g[:,:1],g.shape))
        for folder,age in [('runs',4096),('mixtures',1536)]:
            path=Path(folder)/str(i)
            with np.load(path/'history.npz') as z:
                assert z['log'].shape==(age,18,11)
                assert np.isfinite(z['log']).all()
            with np.load(path/f'eval_{age}.npz') as e:
                assert np.array_equal(e['initial'],g)
                assert np.array_equal(e['gates'][:,5],g[:,5])
                assert e['base'].shape==(18,7,1152,4)
                assert float(e['err'])<2e-5
                assert (e['target'][:,:,384:768,3]!=e['target'][:,:,768:,3]).all()
                assert np.array_equal(e['base'][5::6],e['rewind'][5::6])
                assert not e['delta_perp'][1::6].any()
                assert not e['delta_perp'][4::6].any()
                assert not e['delta_base'][1::6].any()
                if folder=='runs':
                    assert not e['delta_base'][2::6].any()
                    assert not e['delta_base'][3::6].any()
            assert (path/'challenge.npz').exists()
    print('All paired checks passed.')
if __name__=='__main__':run()
