from train import read,dump,digest,validate
from pathlib import Path
import random
validate()
assert not Path('route_lock.json').exists()
jobs=[[],[]]
for task in ('lm','recall'):
    for i in range(8):
        tags=['base','static','shuffle','reverse','dynamic','attenuate']
        seed=39701+i+(100 if task=='recall' else 0)
        random.Random(seed+11021).shuffle(tags)
        for tag in tags:jobs[i%2].append([task,seed,tag,1024])
dump('route_lock.json',dict(jobs=jobs,hashes={p:digest(p) for p in ['route_protocol.md','route_plan.py','route.py','lock.json']}))
