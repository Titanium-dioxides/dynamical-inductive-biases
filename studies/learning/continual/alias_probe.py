"""Counterfactual replacing the incoming mapping with the previous one, keeping its new ID."""
import observe as ob
from stream import *
def alias(seed):
    (x,y,panel,test),lens,perms=make(seed)
    y[:,:,K]=x[:,:,K]
    assert torch.equal(x[:,:,:-1],y[:,:,:-1])
    return (x,y,panel,test),lens,perms
if __name__=='__main__':
    ob.make=alias
    for s in map(int,sys.argv[1:]):
        o=ob.observe(s)
        orig=load(f'obs_{s}.json')
        assert orig['perms']==o['perms']
        delta=max(np.max(np.abs(np.array(r['metrics'])-np.array(q['metrics']))) for r,q in zip(orig['rows'],o['rows']) if r['branch']=='new')
        rows=[r for r in o['rows'] if r['branch']=='stay']
        for r in rows:r['branch']='alias'
        dump(f'alias_{s}.json',dict(seed=s,rows=rows,diff=float(delta),code=sha('alias_probe.py')))
        print(s,delta,flush=True);cleanup()
