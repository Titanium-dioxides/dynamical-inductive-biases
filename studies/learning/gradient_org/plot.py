"""Plot observed gradients and paired differences without external dependencies."""
from summarize import *
from xml.etree import ElementTree as ET
from html import escape
canvas=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="506" viewBox="0 0 1160 506"><rect width="1160" height="506" fill="#f8fafb"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
def text(x,y,s,size=15,fill='#1e3145',weight=400,anchor='start'):
    canvas.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(str(s))}</text>')
def line(x,y,u,v,col='#dbe3ea',w=1):
    canvas.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{w}" stroke-linecap="round"/>')
def dot(x,y,c,r=5):
    canvas.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
text(30,40,'训练中的梯度分化与移植效果',25,weight=700)
text(30,70,'COGS 短句实验    /    左图为 8 个验证模型，右图为 8 组配对训练',15,'#50647a')
line(597,97,597,453)
text(30,116,'全参数梯度的平均绝对余弦',18,weight=600)
text(627,116,'组合集学习曲线平均损失相对标准模型的变化',18,weight=600)
raw=read('whole')
X=lambda i:76+i*338/6000
Y=lambda z:404-z*238
for v in [0,.25,.50,.75,1]:
    line(76,Y(v),414,Y(v))
    text(64,Y(v)+5,f'{v:.2f}',13,'#53677d',anchor='end')
steps=[0,1000,3000,6000]
for step in steps:text(X(step),429,step,13,'#53677d',anchor='middle')
text(232,455,'教师训练步数',14,'#53677d',anchor='middle')
for key,label,c in [('same_same','同名同位置','#16675b'),('same_diff','同名异位置','#285cc1'),('diff_same','异名同位置','#a05700'),('diff_diff','异名异位置','#b53f60')]:
    y=[np.mean([float(r[key+'_abs']) for r in raw if r['block']=='whole' and int(r['step'])==i]) for i in steps]
    for i in range(3):line(X(steps[i]),Y(y[i]),X(steps[i+1]),Y(y[i+1]),c,2.7)
    for i in range(4):dot(X(steps[i]),Y(y[i]),c,4)
    text(426,Y(y[-1])+5,label+'  %.3f'%y[-1],14,c,600)
rows=read('differences')
series=[('schedule','动态接入'),('constant','固定接入'),('forward','仅改前向'),('backward','仅改反向')]
vals=[next(r for r in rows if r['metric']==a+'-original gen_area') for a,b in series]
lo=min(-.025,min(float(r['lo']) for r in vals)-.002)
hi=max(.01,max(float(r['hi']) for r in vals)+.002)
P=lambda v:740+(v-lo)/(hi-lo)*385
for i in range(-5,4):
    v=i/100
    if lo<=v<=hi:
        line(P(v),164,P(v),404,'#8193a1' if i==0 else '#dbe3ea',1.6 if i==0 else 1)
        text(P(v),429,f'{v:.2f}',13,'#53677d',anchor='middle')
for j,((arm,name),r) in enumerate(zip(series,vals)):
    y=196+j*60
    c=['#285cc1','#16675b','#a05700','#b53f60'][j]
    text(627,y+5,name,15,c,600)
    line(P(float(r['lo'])),y,P(float(r['hi'])),y,c,3)
    dot(P(float(r['avg'])),y,c,6)
    text(P(float(r['avg'])),y-12,'%+.4f'%float(r['avg']),14,c,600,'middle')
text(906,455,'负数表示损失降低，横线为配对 95% 区间',14,'#53677d',anchor='middle')
text(30,488,'左图中位置与主动句里的施事、受事同时变化。连线仅连接实测点。',13,'#53677d')
canvas.append('</g></svg>')
out=''.join(canvas)
ET.fromstring(out)
(ROOT/'result.svg').write_text(out,encoding='utf8')
