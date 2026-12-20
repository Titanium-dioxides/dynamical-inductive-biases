"""Pool repeated tasks. Resample the two directions of matched sorting together."""
from report import *
sets={'step2':['step2'],'middle':['middle'],'rank':['rank'],'matched':['equalmin','equalmax'],'geo':['geo'],'code':['code']}
def combine(keys):
    groups=defaultdict(list)
    for task in keys:
        for rep in ([0] if task in ('geo','code') else [0,1]):
            path=ROOT/f'{task}_{rep}'
            data=json.loads(path.with_suffix('.json').read_text())
            for d in data:
                if task.startswith('equal'):
                    assert [x[1] for x in d['a']]==[x[1] for x in d['b']]
                    assert not {y for x,y in d['a']}&{v for q,y,z in d['queries'] for v in (y,z)}
            with path.with_suffix('.csv').open(encoding='utf8',newline='') as f:
                for r in csv.DictReader(f):groups[rep,r['world']].append(r)
    rows=sum(groups.values(),[])
    modes='direct base learned raw raw15 relation learned_raw shuffled same_base same_edit'.split()
    z=dict(n=len(rows),**{k:sum(hit(r,k) for r in rows) for k in modes})
    z.update(eligible=sum(good(r) for r in rows),conditional=sum(good(r)*hit(r,'learned') for r in rows),
             pairs=len(rows)//2,both=sum(hit(rows[i],'learned')*hit(rows[i+1],'learned') for i in range(0,len(rows),2)),
             same_preserved=sum(hit(r,'same_base')*hit(r,'same_edit') for r in rows))
    for k in ['raw','base','raw15','shuffled','learned_raw']:
        vals=[sum(hit(r,'learned')-hit(r,k) for r in pair)/len(pair) for pair in groups.values()]
        z[k+'_gap_pp'],z[k+'_low'],z[k+'_high']=ci(vals)
    return z
if __name__=='__main__':
    table=[dict(task=k,**combine(v)) for k,v in sets.items()]
    with (ROOT/'pooled.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    print(*table[0])
    for row in table:print(*row.values())
