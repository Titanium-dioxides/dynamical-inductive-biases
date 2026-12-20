from analysis import *
def rows(f):
    with open(f+'.csv') as fp:return list(csv.DictReader(fp))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="680" viewBox="0 0 1040 680"><rect width="1040" height="680" fill="#f8fafc"/><g font-family="Microsoft YaHei, sans-serif">']
ink='#20364d';gray='#657c92';light='#d9e2e9';green='#007865';blue='#3d69a4';amber='#b65728'
def text(x,y,s,size=15,c=ink,a='start'):svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{a}">{s}</text>')
def line(x,y,a,b,c=light,w=1):svg.append(f'<path d="M{x} {y} L{a} {b}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,r=5):svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
text(44,46,'冻结 Qwen3-4B 后，何时值得继续计算？',26)
text(44,78,'左图按预测收益分组，右图在另一批新题上检验提前作答。两图使用不同的题目和预算。',15,gray)
text(44,133,'371 题  /  继续至 384 的收益',19)
text(535,133,'183 道新题  /  准确率与实际思考量',19)
x=lambda j:118+97*j
y=lambda v:461-455*v
for p in [0,.1,.2,.3,.4,.5,.6]:
    line(74,y(p),480,y(p));text(66,y(p)+4,str(round(p*100)),13,gray,'end')
text(66,168,'净增加的正确率（百分点）',14,gray)
for j,r in enumerate(rows('quartiles')[:4]):
    v=float(r['delta']);c=green if j>=2 else blue
    line(x(j),461,x(j),y(v),c,50);text(x(j),y(v)-10,f'+{100*v:.1f}',15,c,'middle')
    text(x(j),488,['最低','较低','较高','最高'][j],14,ink,'middle')
text(270,523,'第 128 步隐藏状态预测的收益',15,ink,'middle')
xx=lambda c:573+(c-350)*2.0
yy=lambda p:461-(p-.75)*1100
for p in [.75,.80,.85,.90,.95,1]:
    line(574,yy(p),982,yy(p));text(563,yy(p)+5,f'{p:.0%}',13,gray,'end')
for u in [350,400,450,500,550]:text(xx(u),488,u,14,gray,'middle')
text(772,523,'平均思考词元（不含试答后缀）',15,ink,'middle')
pts=[r for r in rows('future_curve') if r['kind']=='all' and int(r['t'])>=384]
for j,r in enumerate(pts):
    a=xx(float(r['mean_tokens']));b=yy(float(r['accuracy']))
    if j:line(prev[0],prev[1],a,b,gray,2)
    prev=(a,b);dot(a,b,gray);text(a-9,b+19,'上限 '+r['t'],13,ink,'end' if j else 'start')
for j,r in enumerate(rows('single')):
    a=xx(float(r['mean_tokens']));b=yy(float(r['accuracy']))
    dot(a,b,green,6);text(a+(-3 if j else -6),b-(15 if j else 11),'第 '+r['step']+' 步试答',14,green,'start' if j else 'end')
line(44,556,992,556)
text(44,591,'第 384 步试答策略在新题上提前停止 80 题，和上限 640 的基线均答对 178/183。',17)
text(44,628,'阈值取自先前题目。该结果限于四选一的受限读出，未测实际延迟。',15,gray)
svg.append('</g></svg>')
Path('evidence.svg').write_text('\n'.join(svg),encoding='utf8')
