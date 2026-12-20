"""Targeted, full-vocabulary, two-query holdout. Fit is not called here."""
from learn import *
from tasks import GEO,FOLLOW
from hashlib import sha256
from pathlib import Path
import argparse
from batched import run_batch
def compatible(task,row):
    # Receiver inputs remain distinct where possible. Change outputs to follow A.
    b=row['b']
    if task in ('slot','middle'):
        return [(x,x.split()[int(row['source'])]) for x,_ in b]
    if task=='step2' or task=='shift':
        return [(x,str(int(x)+int(row['source']))) for x,_ in b]
    if task=='geo':
        lookup={x:y for x,y,_ in GEO}
        return [(x,lookup[x]) for x,_ in b]
    if task=='rank' or task in FOLLOW:
        fn=min if row['source']=='min' else max
        return [(x,fn(x.split())) for x,_ in b]
    lookup={x.split()[0]:y for x,y in row['a']}
    return [(x,lookup[x.split()[0]]) for x,_ in b]

def targets(t,ys):
    out=tokenize(t,[y if y.isdigit() else ' '+y for y in ys])
    assert out.size(1)==1
    return out.flatten()

@torch.inference_mode()
def test(net,t,g,task,n,seed):
    rows=dataset(task,n,seed)
    paired=[compatible(task,r) for r in rows]
    tags=('Item','Case')
    a,b=[[r[k] for r in rows] for k in ('a','b')]
    scramble=lambda group:[corrupt(x) for x in group]
    def batch(groups):
        packs=[prefixes(t,x,tag) for x,tag in groups]
        assert all(torch.equal(s,packs[0][1]) for _,s in packs)
        return torch.cat([x for x,_ in packs]),packs[0][1]
    original,sites=batch([(a,tags[0]),(b,tags[1]),(paired,tags[1])])
    alt,pos=batch([(scramble(a),tags[0]),(scramble(b),tags[1]),
                   (scramble(paired),tags[1]),(scramble(scramble(a)),tags[0])])
    assert torch.equal(sites,pos) and torch.equal(original[:,sites],alt[:n*3,sites])
    ca,cb,same_c,ca2=signal(cache(net,alt),sites).chunk(4)
    memory=cache(net,original)
    av,bv,same=signal(memory,sites).chunk(3)
    donor,receiver,compatible_mem=[[(k[j*n:(j+1)*n],v[j*n:(j+1)*n]) for k,v in memory] for j in range(3)]
    feat=features(av,bv,ca,cb)
    d=writer(feat,g)
    deltas={'raw':feat[:,0], 'relation':feat[:,1], 'learned':d, 'raw15':1.5*feat[:,0],
            'shuffled':writer(features(ca,bv,ca2,cb),g),
            'reversed_dims':d.flip(-1),
            'learned_raw':writer(feat[:,:1],g[:1]),
            'same_edit':writer(features(av,same,ca,same_c),g)}
    # All edits above are computed before tokenizing either of the two query inputs.
    questions=[x for r in rows for x,_,_ in r['queries']]
    expected=[y for r in rows for _,y,_ in r['queries']]
    prior=[z for r in rows for _,_,z in r['queries']]
    qa=queries(t,questions,tags[0])
    qb=queries(t,questions,tags[1])
    dest,old=targets(t,expected),targets(t,prior)
    assert (dest!=old).all()
    for tag,key,qq,answers in [(tags[0],'a',qa,dest),(tags[1],'b',qb,old)]:
        for i,r in enumerate(rows):
            prefix=''.join(render(r[key],tag))
            for j,(question,y,z) in enumerate(r['queries']):
                suffix=render([(question,y if key=='a' else z)],tag)[0][:-1]
                ix=2*i+j
                assert t.encode(prefix+suffix).ids==t.encode(prefix).ids+qq[ix].tolist()+[int(answers[ix])]
    output=[dict(task=task,world=i//2,query_id=i%2,src=rows[i//2]['source'],
                 recipient=rows[i//2]['receiver'],question=x,desired=expected[i],orig=prior[i])
            for i,x in enumerate(questions)]
    def score(name,logits):
        idx=torch.arange(len(output))
        pred=logits.argmax(-1)
        for i,r in enumerate(output):
            r[name]=t.decode([int(pred[i])])
            r[name+'_hit']=int(pred[i]==dest[i])
            r[name+'_old']=int(pred[i]==old[i])
            r[name+'_margin']=float(logits[i,dest[i]]-logits[i,old[i]])
        print(task,name,int((pred==dest).sum()),int((pred==old).sum()),flush=True)
    cases=[('direct',donor,qa,None),('base',receiver,qb,None)]
    cases.extend((mode,receiver,qb,dv) for mode,dv in deltas.items() if mode!='same_edit')
    cases.extend([('same_base',compatible_mem,qb,None),('same_edit',compatible_mem,qb,deltas['same_edit'])])
    for j in range(0,len(cases),4):
        chosen=cases[j:j+4]
        for case,z in zip(chosen,run_batch(net,chosen,sites)):
            score(case[0],z)
    return output,rows

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--tasks',nargs='+',default=list(TEST+TRAIN),choices=TEST+TRAIN+FOLLOW)
    args.add_argument('--n',type=int,default=24)
    args.add_argument('--rep',type=int,default=0)
    args=args.parse_args()
    g=torch.load(ROOT/'gates.pt',map_location='cpu',weights_only=True)
    print('frozen gates',sha256((ROOT/'gates.pt').read_bytes()).hexdigest(),flush=True)
    net,t=load()
    torch.set_num_threads(4)
    for task in args.tasks:
        start=time.time()
        seed=125243+args.rep if task in FOLLOW else 91370+101*args.rep+(TEST+TRAIN).index(task)
        rows,worlds=test(net,t,g,task,args.n,seed)
        tag=f'{task}_{args.rep}'
        (ROOT/(tag+'.json')).write_text(json.dumps(worlds,indent=1))
        with (ROOT/(tag+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(task,'seconds',round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
