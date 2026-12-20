from pathlib import Path
import json,datetime
print(datetime.datetime.now(datetime.timezone.utc).isoformat())
for f in sorted(Path('jobs').glob('worker*.log')):
    print(f,f.read_text().splitlines()[-1:])
for d in sorted(Path('runs').glob('*')):
    p=d/'progress.json'
    values=[]
    if p.exists():
        v=json.loads(p.read_text())
        w=v['window']
        values=[v['step'],round((v['step']-v['from_step'])/v['elapsed'],2),'steps/s',
                'loss',[round(r[0],4) for r in w['train']],'active',[sum(r) for r in w['enabled']]]
    print(d.name,'done' if (d/'done').exists() else 'started',*values,'eval',len(list(d.glob('eval_*.json'))))
print('completed',len(list(Path('jobs').glob('*.ok'))),'of 8','failed',list(Path('jobs').glob('*.failed')))
