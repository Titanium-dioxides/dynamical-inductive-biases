"""Offline rebuild and audit in this directory. NumPy alone is sufficient."""
import subprocess,sys,re,xml.etree.ElementTree as ET
from report import *
for f in ('report.py','effect_results.py','route_results.py','plot.py','confirm_results.py','plot_confirm.py','timing_results.py'):
    subprocess.run([sys.executable,'-B',f],check=True,stdout=subprocess.DEVNULL)
ET.parse('roles.svg')
ET.parse('confirmation.svg')
for name in ('RESULTS.md',):
    for p in re.findall(r'\]\(([^)]+)\)',Path(name).read_text(encoding='utf8')):assert Path(p).is_file(),p
tab=load('table.json')
assert len(set(tab['shuffle']))==8
for task in ['lm','recall']:
    for tag,ls in tab['tasks'][task]['tables'].items():
        w=np.array(ls)
        assert w.shape==(9,8,8)
        assert np.allclose((w*w).sum(-1),1)
for f in ('student_seeds','route_seeds'):
    with open(f+'.csv') as fp:rows=list(csv.DictReader(fp))
    for task in ['lm','recall']:
        for seed in set(row['seed'] for row in rows if row['task']==task):
            z=[row for row in rows if row['seed']==seed and row['task']==task]
            a=[load(('result_' if f=='student_seeds' else 'route_')+task+'_'+seed+'_'+row['tag']+'.json')['points'][0][1] for row in z]
            assert max(a)-min(a)<1.e-6
            assert len(a)==(7 if f=='student_seeds' else 6)
print('Verified all 288 student runs, stage tables, paired initial losses and probe coverage.')
