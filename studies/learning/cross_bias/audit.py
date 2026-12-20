"""Check all reports, archive contents and the observed counts after running the studies."""
from pathlib import Path
import csv,re,zipfile
import xml.etree.ElementTree as ET
root=Path(__file__).resolve().parent
for path in root.glob('*.py'):
    compile(path.read_text(encoding='utf-8-sig'),str(path),'exec')
for path in root.glob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8-sig')):
        assert (root/link).is_file(),link
ET.parse(root/'comparison.svg')
with zipfile.ZipFile(root/'compact_encoder.zip') as bundle:
    for k in bundle.namelist():
        assert (root/Path(k).name).read_bytes()==bundle.read(k)
for stem,n in [('',144),('fast_',96),('lean_',72)]:
    def load(s):
        with (root/(stem+s+'.csv')).open() as f:
            return list(csv.DictReader(f))
    curves=load('curves')
    assert len(curves)==n*41
    results=load('per_seed')
    assert len(results)==n and all(int(z['reached']) for z in results)
    assert all(int(z['params'])>0 and float(z['seconds'])>0. for z in results)
    print(stem or 'main',n,'runs, all reached')
print('PASS reports, source, package and plot.')
