"""Active/passive diagnostic, real COGS test rows only. No fitting."""
from measure import *
import re
def real():
    forms=[r'[A-Z]\w+ \w+ a \w+ \.',r'A \w+ was \w+ by [A-Z]\w+ \.',r'A \w+ \w+ [A-Z]\w+ \.']
    v=m.vocab();rows=[]
    for i,pattern in enumerate(forms):
        examples=[]
        for x,y,_ in m.rows('test'):
            if not re.fullmatch(pattern,x) or '. agent ' not in y or '. theme ' not in y:continue
            src=x.split()
            pos=0 if i==0 else len(src)-2
            role='agent' if i!=2 else 'theme'
            if not re.search(role+r' \( x _ \d+ , '+src[pos]+r' \)',y):continue
            prefix=m.target(y)[:m.target(y).index(src[pos])]
            if any(w not in v for w in prefix+src):continue
            examples.append((i,x,y,pos,prefix))
        rows.extend(examples[:28])
    def pad(a,length):
        return a+[0]*(length-len(a))
    x=torch.tensor([pad([v[w] for w in a.split()],7) for i,a,b,c,d in rows])
    ins=torch.tensor([pad([m.BOS]+[v[w] for w in d],40) for i,a,b,c,d in rows])
    ix=torch.tensor([len(d) for i,a,b,c,d in rows])
    pos=torch.tensor([c for i,a,b,c,d in rows])
    name=x[torch.arange(len(rows)),pos]
    typ=torch.tensor([i for i,a,b,c,d in rows])
    unrelated=name[:,None]!=name
    labels=['first_agent','last_agent','last_theme']
    masks={}
    for i in range(3):
        for j in range(i,3):
            masks[labels[i]+'__'+labels[j]]=(typ[:,None]==i)&(typ==j)&unrelated
    print('examples',torch.bincount(typ),flush=True)
    return x,ins,ix,name,pos,masks
if __name__=='__main__':
    torch.set_num_threads(2)
    pack=real()
    net=m.Model().eval()
    records=[]
    for seed,step,s in snapshots():
        if seed<818 or step not in [0,6000]:continue
        net.load_state_dict(s)
        records.extend(measure(net,pack,seed,step))
    save('real',records)
