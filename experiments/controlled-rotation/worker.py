from pathlib import Path
import subprocess,os,time,sys,fcntl,datetime,traceback
from model import SEEDS,digest,AGES
def log(*args):print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),*args,flush=True)
gpu=int(sys.argv[1])
assert gpu==3
Path('jobs').mkdir(exist_ok=True)
worker=open(f'jobs/worker{gpu}.lock','a')
fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
log('started',gpu,os.getpid(),digest())
for seed in SEEDS:
    path=Path('jobs')/str(seed)
    if path.with_suffix('.ok').exists() or path.with_suffix('.failed').exists():continue
    with path.with_suffix('.claim').open('a') as file:
        try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        if path.with_suffix('.ok').exists() or path.with_suffix('.failed').exists():continue
        for attempt in [1,2]:
            subprocess.run(['sha256sum','--quiet','-c','locked.sha256'],check=True)
            log('training',seed,attempt)
            with path.with_suffix('.log').open('a') as out:
                code=subprocess.call([sys.executable,'-u','train.py',str(seed)],stdout=out,stderr=subprocess.STDOUT)
            d=Path('runs')/str(seed)
            if not code and (d/'done').exists() and all((d/f'eval_{t}.json').exists() and (d/f'eval_{t}.npz').exists() for t in AGES):
                path.with_suffix('.ok').write_text(digest())
                log('finished',seed)
                break
            log('error',seed,code)
            if attempt==1:time.sleep(20)
            else:
                path.with_suffix('.failed').write_text(str(code))
                log('stopping after repeated error')
                sys.exit(1)
    if all(Path(f'jobs/{s}.ok').exists() for s in SEEDS):
        subprocess.run([sys.executable,'summary.py','--final'],check=True)
log('queue drained',gpu)
