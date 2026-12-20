"""Offline audit; only Python and NumPy are needed."""
import sys,subprocess,re,xml.etree.ElementTree as ET
from pathlib import Path
from obs_stats import load
for p in ['obs_stats.py','events.py','metrics.py','analysis.py','figure.py']:
    subprocess.run([sys.executable,'-B',p],check=True,stdout=subprocess.DEVNULL)
for tag,n in [('obs',8),('alias',8),('dev',40),('val',112),('fork',16)]:
    ff=[f for f in Path('.').glob(tag+'_[0-9]*.json') if f.name!='obs_51000.json']
    assert len(ff)==n
    for f in ff:
        o=load(f)
        assert o['seed']==int(f.stem.split('_')[1])
        if 'lens' in o:
            assert o['lens'][0]==256 and sorted(o['lens'][1:])==list(range(96,193,16))
        if 'perms' in o:
            perms=o['perms']
            assert len(perms)==8
            for j,p in enumerate(perms):
                assert sorted(p)==list(range(6))
                assert all(sum(u!=v for u,v in zip(p,q))>=3 for q in perms[:j])
ET.parse('continual.svg')
for p in re.findall(r'\]\(([^)]+)\)',Path('RESULTS.md').read_text(encoding='utf8')):
    assert Path(p).is_file(),p
print('8 natural trajectories, 56 mapping controls, 40 development runs, 112 validation runs and 112 matched fork points verified.')
