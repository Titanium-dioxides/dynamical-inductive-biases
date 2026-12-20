"""Produce an offline chart of actual evaluation records. No model inference."""
import json,csv
from pathlib import Path
from summarize import METHODS,AGES,KINDS
def table(f,keys):
    d={}
    for r in csv.DictReader(open(f+'.csv')):
        name='|'.join(r[k] for k in keys.split())
        d[name]=[round(100*float(r[k]),4) for k in ('mean','lo','hi')]
    return d
charts={
  'content':table('content','age method kind delay metric'),
  'stress':table('stress','method kind scenario step metric'),
  'contentswap':table('content_swap','kind delay probe metric'),
  'stream':table('stream','age method kind bucket metric'),
  'trials':table('trials','age method task kind delay metric'),
  'layers':table('layers','age layer metric'),
  'assoc':table('association','age kind method metric'),
  'functional':table('functional','kind probe'),
  'assocswap':table('association_swap','age kind probe metric')
}
points=[r for r in csv.DictReader(open('summary_seeds.csv')) if r['method']=='adaptive']
byseed={r['seed']+'|'+r['age']:[float(r['update'])*100,float(r['long_last'])*100] for r in points}
data=json.dumps(dict(charts=charts,points=byseed),separators=(',',':'))
Path('explore.html').write_text(Path('view.html.in').read_text(encoding='utf-8').replace('__RESULTS__',data),encoding='utf-8')
