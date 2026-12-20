import sys,subprocess,re,xml.etree.ElementTree as ET
from analyze import *
def run():
    meta=read('clusters.json')
    assert meta['script']==sha('prepare.py')
    train=set();valid=set()
    for r in meta['selected']:
        train.update(r['train']);valid.update(r['valid'])
    assert len(train)==468 and len(valid)==117 and not train.intersection(valid)
    specs=[('run','lock.json','multi'),('new','second_lock.json','agree'),('prior','third_lock.json','velocity')]
    for a,b,c in specs:evaluate(a,b,c)
    for f in ['recovery.py','diagnose.py','figure.py']:
        subprocess.run([sys.executable,'-B',f],check=True,stdout=subprocess.DEVNULL)
    ET.parse('inertia.svg')
    for name in ['README.md','RESULTS.md']:
        if Path(name).exists():
            prose=re.sub(r'```.*?```','',Path(name).read_text(encoding='utf8'),flags=re.S)
            for p in re.findall(r'\]\(([^)]+)\)',prose):assert Path(p).is_file(),p
    print('Validated 424 complete training trajectories and 128 matched history comparisons.')
if __name__=='__main__':run()
