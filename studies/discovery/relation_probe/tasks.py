"""Synthetic contexts. Rule names and answer keys stay in the generator/scorer."""
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'rule_probe'))
from base import WORDS, load, DynamicCache

GEO=[tuple(s.split()) for s in """France Paris French
Italy Rome Italian
Germany Berlin German
Portugal Lisbon Portuguese
Spain Madrid Spanish
Canada Ottawa Canadian
Japan Tokyo Japanese
China Beijing Chinese
Russia Moscow Russian
Australia Canberra Australian
England London English
Turkey Ankara Turkish
Egypt Cairo Egyptian
Austria Vienna Austrian
Greece Athens Greek
Iran Tehran Iranian
Poland Warsaw Polish
Sweden Stockholm Swedish
Korea Seoul Korean
Denmark Copenhagen Danish
Thailand Bangkok Thai
Finland Helsinki Finnish
Norway Oslo Norwegian
Ireland Dublin Irish
Pakistan Islamabad Pakistani
Hungary Budapest Hungarian""".splitlines()]
TRAIN=('shift','slot')
TEST=('step2','middle','rank','geo','code')
FOLLOW=('equalmin','equalmax')
def dataset(task,n,seed):
    rng=random.Random(seed)
    out=[]
    for i in range(n):
        def pair(label1,label2,a,b,queries):
            assert len(a)==len(b)==3
            assert not ({x for x,_,_ in queries}&{x for x,y in a+b})
            assert all(y!=z for x,y,z in queries)
            out.append(dict(world=i,source=label1,receiver=label2,a=a,b=b,queries=queries))
        if task in ('slot','middle'):
            j,k=(0,2) if task=='slot' else (1,(0,2)[i%2])
            words=rng.sample(WORDS,24)
            items=[words[t:t+3] for t in range(0,24,3)]
            def row(w,r):return (' '.join(w),w[r])
            pair(str(j),str(k),[row(w,j) for w in items[:3]],[row(w,k) for w in items[3:6]],
                 [(' '.join(w),w[j],w[k]) for w in items[6:]])
        elif task in ('shift','step2'):
            # Both sides must be able to answer the same two held-out inputs.
            j,k=((-1,1) if task=='shift' else ((-2,2)[i%2],(1,-1)[i%2]))
            pool=list(range(1,9) if task=='shift' else range(2,8))
            rng.shuffle(pool)
            def examples(r):return [(str(x),str(x+r)) for x in rng.sample(pool[2:],3)]
            pair(str(j),str(k),examples(j),examples(k),[(str(x),str(x+j),str(x+k)) for x in pool[:2]])
        elif task in FOLLOW:
            # Matched labels. The min and max demonstrations yield exactly the same
            # sequence, each answer occurs once in each position in both blocks.
            answers=rng.sample(range(2,8),3)
            def construct(low):
                triples=[]
                for y,index in zip(answers,rng.sample(range(3),3)):
                    options=range(y+1,10) if low else range(y)
                    w=rng.sample(options,2)
                    w.insert(index,y)
                    triples.append((' '.join(map(str,w)),str(y)))
                return triples
            left,right=construct(True),construct(False)
            questions=[]
            while len(questions)<2:
                w=rng.sample(range(10),3)
                if min(w) in answers or max(w) in answers:continue
                text=' '.join(map(str,w))
                if text in [item[0] for item in questions]:continue
                questions.append((text,str(min(w)),str(max(w))))
            if task=='equalmin':
                pair('min','max',left,right,questions)
            else:
                pair('max','min',right,left,[(x,z,y) for x,y,z in questions])
        elif task=='rank':
            items=[]
            # Counterbalance the positions of max and min across the demonstrations.
            for start in range(2):
                order=rng.sample([0,1,2],3)
                for offset in range(3):
                    digits=sorted(rng.sample(range(10),3))
                    items.append([digits[order[(offset+t)%3]] for t in range(3)])
            while len(items)<8:
                w=rng.sample(range(10),3)
                if w not in items:items.append(w)
            def row(w,fn):return (' '.join(map(str,w)),str(fn(w)))
            pair('min','max',[row(w,min) for w in items[:3]],[row(w,max) for w in items[3:6]],
                 [(row(w,min)[0],str(min(w)),str(max(w))) for w in items[6:]])
        elif task=='geo':
            g=rng.sample(GEO,8)
            pair('capital','demonym',[(x,y) for x,y,z in g[:3]],[(x,z) for x,y,z in g[3:6]],g[6:])
        elif task=='code':
            # Fresh random dictionary; tests reuse of known keys under new distractors.
            w=rng.sample(WORDS,14)
            keys,labels=w[:3],w[3:6]
            def row(j,s,r):return (keys[j]+' '+w[s],labels[(j+r)%3])
            pair('map_a','map_b',[row(j,6+j,0) for j in range(3)],
                [row(j,9+j,1) for j in rng.sample(range(3),3)],
                [(row(j,12+t,0)[0],labels[j],labels[(j+1)%3]) for t,j in enumerate(rng.sample(range(3),2))])
        else:raise ValueError(task)
    return out

