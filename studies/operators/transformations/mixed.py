"""Follow-up. Six equal-budget mixtures, 16 channel pairs per block."""
import ops
from ops import *
MIX=('three','without_order','without_shear','without_axis','with_rotation','three_frozen')
LAYOUT=('SDO','SDD','DDO','SOO','SRO','SDO')
def mixed_table(g,perp=False):
    a,b=g.unbind(-1)
    one,zero=torch.ones_like(a),torch.zeros_like(a)
    x=1-2*a;y=1-2*b
    forms={'D':(x,zero,zero,y),'S':(one,(a-b)*.125,zero,one),
           'R':((1-a)*y,-a*y,a*y,(1-a)*y),
           'O':((1-b)*x,b,b*x,1-b)}
    if perp:forms['O']=forms['D']
    # True deactivation of blocks for held-out intervention only.
    forms['I']=(one,zero,zero,one)
    values=[]
    for k in range(4):
        rows=[]
        for j,group in enumerate(LAYOUT):
            rows.append(torch.cat([forms[t][k][:,j,:,16*i:16*i+16] for i,t in enumerate(group)],-1))
        values.append(torch.stack(rows,1).flatten(0,1))
    return torch.stack(values,-1).reshape(M,3,P,2,2),g.flatten(0,1).new_zeros(M,3,P,2)
def setup():
    ops.root=Path('mixtures')/str(PART)
    ops.table=mixed_table
    ops.STEPS=1536
    ops.RULES=MIX
if __name__=='__main__':
    setup()
    ops.train(ops.STEPS)
