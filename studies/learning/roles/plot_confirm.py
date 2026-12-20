from report import *
import xml.etree.ElementTree as et
def csvrows(f):
    with open(f+'.csv') as inp:return list(csv.DictReader(inp))
table=csvrows('confirm_means')
rows=csvrows('confirm_seeds')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="630" viewBox="0 0 1040 630"><rect width="1040" height="630" fill="#f7f9fc"/><g font-family="Microsoft YaHei, sans-serif">']
def t(x,y,label,s=15,c='#243549',a='start'):svg.append(f'<text x="{x}" y="{y}" font-size="{s}" text-anchor="{a}" fill="{c}">{label}</text>')
def l(x,y,u,v,c='#dae1ea',w=1):svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,r=4):svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
t(40,48,'配对检索   /   跨层反向传递减弱的独立复核',24)
t(40,78,'左图显示前 160 步的监测准确率。右图每个点为一个新种子，竖线标出均值。',15)
t(42,129,'前期学习速度',19)
t(528,129,'全程曲线平均 NLL · 低值更好',19)
tags=['base','constant','fixed','backwards','permuted','uniform','extracted']
names=['原网','全程均匀','固定关系','时间倒放','模块置换','分阶段均匀','提取关系']
cs=['#485d77','#7e91aa','#7e91aa','#7e91aa','#7e91aa','#b67429','#008276']
x=lambda v:88+374*v/160
y=lambda v:460-275*v
for v in [0,.25,.5,.75,1]:
    l(x(0),y(v),x(160),y(v))
    t(75,y(v)+4,f'{v*100:g}%',13,a='end')
for v in [0,32,64,96,128,160]:
    t(x(v),486,v,13,a='middle')
for j,k in enumerate([0,5,6]):
    pts=np.mean([np.array(load("cf_%s_%s.json"%(s,tags[k]))['points'])[:21,:3] for s in range(40101,40109)],axis=0)
    for a,b in zip(pts,pts[1:]):l(x(a[0]),y(a[2]),x(b[0]),y(b[2]),cs[k],2.5)
    for z in pts[::2]:dot(x(z[0]),y(z[2]),cs[k],3)
    l(65+j*142,532,86+j*142,532,cs[k],3)
    t(94+j*142,537,names[k],14,cs[k])
loss=np.array([float(r['auc']) for r in rows])
xx=lambda v:645+(v-loss.min())/(loss.max()-loss.min())*264
for v in np.linspace(loss.min(),loss.max(),5):
    l(xx(v),155,xx(v),499)
    t(xx(v),526,f'{v:.3f}',12,a='middle')
for k,tag in enumerate(tags):
    yy=178+49*k
    vals=[float(r['auc']) for r in rows if r['tag']==tag]
    t(534,yy+5,names[k],15,cs[k] if k in [0,5,6] else '#3e5165')
    for u,v in enumerate(vals):dot(xx(v),yy+(u-3.5)*3.3,cs[k],3)
    m=xx(np.mean(vals));l(m,yy-17,m,yy+17,cs[k],3)
    t(994,yy+5,f'{np.mean(vals):.4f}',15,a='end')
l(40,565,1000,565)
t(42,598,'所有组共用同一前向结构。分阶段均匀组仅保留每阶段平均强度，全程均匀组还去掉了时序。',15)
svg.append('</g></svg>')
Path('confirmation.svg').write_text('\n'.join(svg),encoding='utf8')
et.parse('confirmation.svg')
