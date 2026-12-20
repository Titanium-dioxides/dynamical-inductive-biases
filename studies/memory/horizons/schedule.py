from stories import *
import sys,json,hashlib,subprocess
from pathlib import Path
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
if __name__=='__main__':
    files=['model.py','train.py','stories.py','schedule.py']
    spec=dict(ages=AGES,seeds=SEEDS,source={f:sha(f) for f in files})
    if sys.argv[1]=='lock':
        Path('runs').mkdir()
        with open('trainplan.json','x') as fp:json.dump(spec,fp,indent=2)
    else:
        assert json.load(open('trainplan.json'))==spec
        for seed in SEEDS[int(sys.argv[1])::int(sys.argv[2])]:
            out=Path(f'runs/done_{seed}.json')
            if out.exists():continue
            subprocess.run([sys.executable,'-Bu','train.py',str(seed),'runs',*map(str,AGES)],check=True)
            fs=[f'runs/train_{seed}.npz']+[f'runs/net_{seed}_{age}.npz' for age in AGES]
            out.write_text(json.dumps({f:sha(f) for f in fs},indent=2))
            print('done',seed,flush=True)
