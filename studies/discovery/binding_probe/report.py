"""Summarize raw observations; one unit is a training seed or a three-query world."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def read(name):
    with (HERE/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def probe():
    data = read('probe.csv')
    print('COGS gen, % across seeds. Columns: clean target, donor, other correct, joint, donor SD')
    for step in ['3000','6000']:
        for mode in dict.fromkeys(r['mode'] for r in data):
            rows = [r for r in data if (r['step'],r['split'],r['mode'])==(step,'gen',mode)]
            byseed = defaultdict(list)
            for r in rows:
                byseed[r['seed']].append([100*int(r[k])/int(r['n']) for k in ['clean','donor','other','joint']])
            z = np.array(list(byseed.values())).mean(1)
            assert z.shape==(16,4)
            print(step, mode, *z.mean(0).round(2),round(z[:,1].std(ddof=1),2))

def qwen(task):
    data = read(task+'_24.csv')
    groups = defaultdict(lambda: defaultdict(list))
    for r in data:
        groups[r['mode']][r['world']].append(r)
    print(task,'counts: changed/48, unchanged/24, all/24, full changed/48, full unchanged/24, full all/24, mean logit margin')
    assert len(groups)==15
    outcomes = {}
    for mode, worlds in groups.items():
        out = []
        for rows in worlds.values():
            change = [r for r in rows if r['original']!=r['desired']]
            hold, = [r for r in rows if r['original']==r['desired']]
            assert len(change)==2
            hits = sum(r['choice']==r['desired'] for r in change)
            kept = hold['choice']==hold['desired']
            full = sum(int(r['full_hit']) for r in change)
            other = int(hold['full_hit'])
            out.append([hits, kept, hits==2 and kept, full,other,full==2 and other,
                        np.mean([float(r['margin']) for r in change])])
        z = np.array(out)
        assert z.shape==(24,7)
        print(mode,*z[:,:6].sum(0).astype(int),round(z[:,-1].mean(),3))
        outcomes[mode] = z
    for kind in ['names','values']:
        k,v = [outcomes[kind+'_attr_'+s] for s in 'kv']
        delta = (k-v)[:,0]/2
        sample = np.random.default_rng(5).choice(delta,(10000,len(delta))).mean(1)
        print(kind,'paired K-V (pp), bootstrap across worlds',round(delta.mean()*100,1),
              np.round(np.percentile(sample,[2.5,97.5])*100,1))

def compose(stem,task):
    groups = defaultdict(lambda: defaultdict(list))
    for r in read(f'{stem}_{task}.csv'):
        groups[r['mode']][r['world']].append(r)
    print(stem,task,'cycle hits /108, all /36, novel /36, full novel /36, full cycle /108, reverse /108')
    effects = {}
    for mode,worlds in groups.items():
        assert len(worlds)==36
        out=[]
        for rows in worlds.values():
            novel, = [r for r in rows if r['cycle'] not in (r['name_source'],r['value_source'])]
            hits = sum(r['choice']==r['cycle'] for r in rows)
            check = all(r['cycle']==r['desired'] for r in rows)
            out.append([hits, hits==3, novel['choice']==novel['cycle'],
                     int(novel['full_hit']) if check else -1,
                     sum(int(r['full_hit']) for r in rows) if check else -1,
                     sum(r['choice']==r['reverse'] for r in rows)])
        z = np.array(out)
        print(mode,*[v if v>=0 else '-' for v in z.sum(0)])
        effects[mode] = z
    d = (effects['early_k_late_v']-effects['late_k_early_v'])[:,0]/3
    bootstrap = np.random.default_rng(100).choice(d,(10000,len(d))).mean(1)
    print('early K late V minus late K early V (pp), bootstrap over worlds',
          round(d.mean()*100,1),np.round(np.percentile(bootstrap,[2.5,97.5])*100,1))


if __name__=='__main__':
    probe()
    for task in ['city','color']:
        if (HERE/(task+'_24.csv')).exists():
            qwen(task)
        for stem in ['compose','varied']:
            if (HERE/f'{stem}_{task}.csv').exists():
                compose(stem,task)
