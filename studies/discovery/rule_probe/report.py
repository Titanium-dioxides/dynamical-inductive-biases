"""Recompute counts and check controls, using only the standard library."""
from pathlib import Path
import csv
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parent
def read(file):
    with (ROOT/(file+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def group(z,key):
    g=defaultdict(list)
    for r in z:g[key(r)].append(r)
    return g
data=read('holdout')
assert len(data)==360
for r in data:
    assert r['x'] not in r['source']+r['recipient']
    assert int(r['x'])+int(r['new'])==int(r['target'])
for z in group(data,lambda r:(r['source'],r['new'])).values():
    assert len({(r['code0'],r['code1']) for r in z})==1
for z in group(data,lambda r:(r['recipient'],r['old'])).values():
    assert len({(r['old0'],r['old1']) for r in z})==1
print('Holdout: N, source correct, base follows target, raw swap, gain 1.5, base follows original, pairs both correct')
for key,z in group(data,lambda r:r['split']).items():
    for k,b in [('all',z)]+list(group(z,lambda r:r['new']).items()):
        pairs=group(b,lambda r:(r['source'],r['recipient'],r['new'],r['old']))
        assert all(len(x)==2 for x in pairs.values())
        print(key,k,len(b),*[sum(r[m]==r['target'] for r in b) for m in ['direct','base','swap','gain']],
              sum(r['base']==r['original'] for r in b),sum(all(r['gain']==r['target'] for r in x) for x in pairs.values()),'/',len(pairs))
    h=[r for r in z if r['direct']==r['target'] and r['base']==r['original']]
    print('when both originals correct:',sum(r['gain']==r['target'] for r in h),'/',len(h))
for stem in ('scan','locate','validation','compress','blind','execution'):
    groups=group(read(stem),lambda r:r['mode'])
    print(stem, 'N hit kept mean logit margin')
    for k,z in groups.items():
        print(k,len(z),sum(int(r['hit']) for r in z),sum(int(r['kept']) for r in z),
              round(sum(float(r['margin']) for r in z)/len(z),3))
    if stem=='execution':
        assert [r['pred'] for r in groups['attn_all']]==[r['pred'] for r in groups['base']]
        assert [r['pred'] for r in groups['blind']]==[r['pred'] for r in read('blind') if r['mode']=='blind_1.5']
print('formation: module, zero-based range, location, projection retained')
for r in read('formation'): print(*r.values())
z=read('cycles')
print('cycle majority larger dot product:',sum(int(r['nearer']) for r in z),'/',len(z))
