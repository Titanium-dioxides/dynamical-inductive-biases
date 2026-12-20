import sys,subprocess,xml.etree.ElementTree as ET,re
from analysis import *
for script in ['analysis','timeline','anticipate','single','plot']:
    subprocess.run([sys.executable,'-B',script+'.py'],check=True,stdout=subprocess.DEVNULL)
ET.parse('evidence.svg')
for p in re.findall(r'\]\(([^)]+)\)',Path('RESULTS.md').read_text(encoding='utf8')):
    assert p.startswith('https://') or Path(p).is_file(),p
seen={r['text'].split('\n')[0] for r in bank(0,48)}
for s,n in enumerate([381,371,93,183],1):
    z=collect(s,seen)
    assert len(z['idx'])==n
with open('single.csv') as f:gate=list(csv.DictReader(f))[-1]
j=list(z['budgets']).index(int(gate['step']))
exit_mask=(z['stop']>=384)&(z['conf'][:,j]>np.float32(gate['threshold']))
assert exit_mask.sum()==80
assert np.all(z['ok'][exit_mask,j]==1)
assert np.array_equal(z['pred'][exit_mask,j],z['pred'][exit_mask,-1])
assert z['ok'][:,-1].sum()==178
assert len(list(Path('.').glob('run_[1-4]_*.npz')))==16
print('Verified 16 batches, 1028 distinct questions, all reports and 80 individual early exits.')
