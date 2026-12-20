"""Recompute all counts without torch. Bootstrap by two-query world, never by token."""
import csv, json, random, math
from pathlib import Path
from collections import defaultdict
import argparse
ROOT=Path(__file__).resolve().parent
TASKS=['step2','middle','rank','geo','code','slot','shift','equalmin','equalmax']
def hit(r,m):return int(r[m+'_hit'])
def good(r):return hit(r,'direct') and int(r['base_old'])
def ci(values):
    rng=random.Random(121)
    n=len(values)
    means=sorted(sum(rng.choices(values,k=n))*100/n for _ in range(5000))
    return tuple(round(x,1) for x in (sum(values)*100/n,means[124],means[4874]))

def calc(task,rep):
    stem=f'{task}_{rep}'
    with (ROOT/(stem+'.csv')).open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    specs=json.loads((ROOT/(stem+'.json')).read_text())
    worlds=defaultdict(list)
    modes=[k[:-4] for k in rows[0] if k.endswith('_hit')]
    for r in rows:
        i,j=int(r['world']),int(r['query_id'])
        a=specs[i]
        assert [r['question'],r['desired'],r['orig']]==a['queries'][j]
        assert r['question'] not in [q for q,y in a['a']+a['b']]
        for m in modes:
            assert int(r[m].strip()==r['desired'])==hit(r,m)
            assert int(r[m].strip()==r['orig'])==int(r[m+'_old'])
        worlds[i].append(r)
    assert len(worlds)==len(specs) and all(len(v)==2 for v in worlds.values())
    ok=[r for r in rows if good(r)]
    count=lambda z,m:sum(hit(r,m) for r in z)
    result=dict(task=task,n=len(rows),**{m:count(rows,m) for m in modes},
                old=sum(int(r['base_old']) for r in rows),eligible=len(ok),conditional=count(ok,'learned'),
                conditional_raw=count(ok,'raw'),conditional_shuffled=count(ok,'shuffled'),
                both=sum(count(z,'learned')==2 for z in worlds.values()),pairs=len(worlds),
                same_preserved=sum(hit(r,'same_base') and hit(r,'same_edit') for r in rows),
                clean_answer_absent=sum(all(r['desired']!=y for x,y in specs[int(r['world'])]['a']+specs[int(r['world'])]['b']) for r in rows))
    for ctrl in ['base','raw','raw15','shuffled','learned_raw','reversed_dims']:
        lo=ci([(count(z,'learned')-count(z,ctrl))/2 for z in worlds.values()])
        result[ctrl+'_gap_pp'],result[ctrl+'_low'],result[ctrl+'_high']=lo
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rep',type=int,default=0)
    a=p.parse_args()
    rows=[calc(k,a.rep) for k in TASKS if (ROOT/f'{k}_{a.rep}.csv').exists()]
    if rows:
        with (ROOT/f'report_{a.rep}.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        fields=list(rows[0])[:23]
        print(*fields)
        for r in rows: print(*(r[k] for k in fields))
        for r in rows:print(r['task'],*[f'{k} {r[k+"_gap_pp"]} [{r[k+"_low"]},{r[k+"_high"]}]' for k in ['raw','shuffled','learned_raw']])
