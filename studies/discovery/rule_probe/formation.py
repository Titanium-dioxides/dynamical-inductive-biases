"""Formation: paired order controls, then causal intervention during source encoding."""
from execution import *
from holdout import SOURCE,TARGET,edited,infer

@torch.inference_mode()
def main(net,t):
    p=torch.load(ROOT/'projector.pt',weights_only=True)
    # Outputs 2,3,4 or 5,6,7 have the same identity baseline for all three rules.
    groups=[(seq,r) for trio in [(2,3,4),(5,6,7)] for seq in permutations(trio) for r in RULES]
    def get(texts,attach=None):
        handles=[]
        if attach:attach(handles)
        try:
            z=net.model(input_ids=tokens(t,texts),use_cache=True).past_key_values
            return encode(read_v(z),p)
        finally:
            for h in handles:h.remove()
    ref=[prompt(seq,0,SOURCE) for seq,r in groups]
    source=[prompt([y-r for y in seq],r,SOURCE) for seq,r in groups]
    clean={}
    identity=get(ref,hooks(net,clean,record=True))
    full=get(source)
    genuine=full-identity
    rows=[]
    for kind in ['attn','mlp']:
        for start,end in [(0,8),(8,16),(16,20),(20,28),(0,28)]:
            for site,idx in [('answer',[6,14,22]),('arrow',[4,12,20])]:
                code=get(source,hooks(net,clean,kind=kind,layers=range(start,end),site=idx))
                kept=((code-identity)*genuine).sum()/genuine.square().sum()
                rows.append(dict(module=kind,start=start,end=end,site=site,retained=float(kept)))
                print(kind,start,end,site,round(float(kept),3),flush=True)
    save('formation',rows)
    # Same input and output multiset. Identity vs cycles with majority +1 or -1.
    # One example contradicts this majority in each cycle, balancing the average delta to zero.
    context=[]
    for seq,r in groups:
        lo=min(seq)
        context.append(''.join(line(x,lo+(x-lo+r)%3,SOURCE) for x in seq))
    codes=get(context)
    scores=[]
    for i,(seq,r) in enumerate(groups):
        if not r:continue
        j=i-r
        dot=lambda a,b:float(a@b)
        direction=full[i]-full[j]
        d=codes[i]-codes[j]
        scores.append(dict(inputs=''.join(map(str,seq)),majority=r,
            exception_pos=seq.index(max(seq) if r==1 else min(seq))+1,
            alignment=dot(d,direction)/dot(direction,direction),
            nearer=int(dot(d,direction)>dot(d,full[j-r]-full[j]))))
    save('cycles',scores)

if __name__=='__main__':
    main(*load())
