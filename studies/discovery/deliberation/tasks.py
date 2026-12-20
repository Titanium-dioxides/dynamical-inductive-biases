"""Balanced 4-way synthetic questions. Answers determined by disjoint deterministic generators."""
import random
def bank(split,n):
    assert n%16==0
    rng=random.Random(61000+split)
    data=[]
    for kind in ['calc','swap','date','order']:
        labels=list(range(4))*(n//16)
        rng.shuffle(labels)
        for j,y in enumerate(labels):
            level=j%4
            if kind=='calc':
                a=rng.randint(11,89);b=rng.randint(3,[6,12,27,59][level]);c=rng.randint(2,48)
                op=rng.choice([-1,1])
                ans=a*b+op*c
                options=[ans+x for x in rng.sample([-2,2,-10,10,-1,1,-20,20],3)]
                q=f"What is {a} times {b} {'plus' if op==1 else 'minus'} {c}?"
            if kind=='swap':
                people=rng.sample('ABCDEFGH',4)
                colors=rng.sample(['red','blue','green','black','white','pink','gray','yellow'],4)
                q='Each person has a ball. '+', '.join(p+' has '+a for p,a in zip(people,colors))+'.'
                state=dict(zip(people,colors));prev=set()
                for i in range([1,2,4,6][level]):
                    a,b=rng.sample(people,2)
                    while {a,b}==prev:a,b=rng.sample(people,2)
                    prev={a,b}
                    q+=f' {a} and {b} swap balls.'
                    state[a],state[b]=state[b],state[a]
                p=rng.choice(people);q+=f' Which color does {p} hold now?'
                ans=state[p];options=[c for c in colors if c!=ans]
            if kind=='date':
                days=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
                a=rng.randrange(7);d=rng.randrange(1,[10,40,120,500][level]);sg=rng.choice([-1,1])
                q=f"Today is {days[a]}. What day of the week {'will it be' if sg==1 else 'was it'} {d} days {'from today' if sg==1 else 'ago'}?"
                ans=days[(a+sg*d)%7];options=rng.sample([a for a in days if a!=ans],3)
            if kind=='order':
                people=rng.sample(['John','Max','Jane','Paul','Tina','Leo','Mia','Hugo','Emma','May','Sam','Bill'],4+level)
                edges=[f'{a} is taller than {b}.' if rng.randrange(2) else f'{b} is shorter than {a}.' for a,b in zip(people,people[1:])]
                rng.shuffle(edges);k=rng.choice([0,1,-2,-1])
                q=' '.join(edges)+' Who is the '+{0:'tallest',1:'second tallest',-2:'second shortest',-1:'shortest'}[k]+'?'
                ans=people[k];options=rng.sample([p for p in people if p!=ans],3)
            rng.shuffle(options);options.insert(y,ans)
            text=q+'\n'+'  '.join(f'{l}) {a}' for l,a in zip('ABCD',options))+'\nRespond with only the letter of the correct option.'
            data.append(dict(text=text,kind=kind,level=level,y=y))
    rng.shuffle(data)
    return data
