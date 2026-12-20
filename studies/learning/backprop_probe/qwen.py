"""Grouped-query VO alignment. Two adjacent query heads consume the same V."""
from pathlib import Path
import csv,os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
file=Path.home()/'.cache/binding_probe/Qwen3-0.6B/model.safetensors'
def unit(x):
    y=x-np.eye(128)*np.trace(x,axis1=1,axis2=2)[:,None,None]/128
    return y/np.linalg.norm(y,axis=(1,2),keepdims=True)
with file.open('rb') as f:
    sz=int.from_bytes(f.read(8),'little')
    hdr=json.loads(f.read(sz))
    def weight(i,name):
        z=hdr[f'model.layers.{i}.self_attn.{name}_proj.weight']
        a,b=z['data_offsets']
        f.seek(8+sz+a)
        assert z['dtype']=='BF16'
        return (np.frombuffer(f.read(b-a),'<u2').astype('<u4')<<16).view('<f4').reshape(z['shape'])
    rows=[]
    for i in range(28):
        a=weight(i,'v').reshape(8,128,1024)
        b=weight(i,'o').T.reshape(8,2,128,1024).transpose(0,2,1,3).reshape(8,128,2048)
        x,y=unit(a@a.transpose(0,2,1)),unit(b@b.transpose(0,2,1))
        yy=y[:,::-1,::-1]
        pair=np.einsum('aij,bij->ab',x,y)
        for j in range(8):
            rows.append(dict(layer=i+1,head=j+1,aligned=pair[j,j],other=np.delete(pair[j],j).mean(),reverse=(x[j]*yy[j]).sum()))
with (ROOT/'qwen.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for key in ('aligned','other','reverse'):
    arr=np.array([r[key] for r in rows])
    print(key,arr.mean(),np.median(arr),arr.reshape(28,8).mean(1).round(2))
