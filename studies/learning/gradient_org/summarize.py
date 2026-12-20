from pathlib import Path
import csv,numpy as np
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def dump(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def aggregate(name):
    data=read(name)
    out=[]
    for block in dict.fromkeys(r['block'] for r in data):
        for obj in ['ce','fixed']:
            for step in ('0','1000','3000','6000'):
                z=[r for r in data if r['block']==block and r['step']==step and r['objective'].startswith(obj)]
                d={k:np.mean([float(t[k]) for t in z]) for k in list(z[0])[4:] if z[0][k]}
                out.append(dict(block=block,obj=obj,step=step,locality=d.pop('locality',''),**d))
    dump(name+'_means',out)
    return out
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        z=aggregate(name)
        for o in ['fixed','ce']:
            print(name,o,'same name different role | different name same role abs | different both abs | locality')
            for b in dict.fromkeys(t['block'] for t in z):
                r=[t for t in z if t['obj']==o and t['block']==b]
                print(b,*[' '.join('%.2f'%p[k] for p in r) for k in ('same_diff','diff_same_abs','diff_diff_abs','locality') if r[0][k]!=''],sep=' | ')
