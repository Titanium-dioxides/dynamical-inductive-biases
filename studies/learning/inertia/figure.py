from analyze import *
def load_rows(name):
    with open(name+'.csv',newline='') as f:return list(csv.DictReader(f))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="620" viewBox="0 0 1080 620"><rect width="1080" height="620" fill="#f7f9fc"/><g font-family="Microsoft YaHei, sans-serif">']
ink='#1a344b';grid='#d8e2e9';base='#7d91a7';green='#007865';rust='#ae512a'
def text(x,y,s,size=15,c=ink,a='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{a}">{s}</text>')
def line(x,y,u,v,c=grid,w=1):svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
def point(x,y,c):svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}"/>')
text(40,48,'路径复用明显增加，留出文本的预测损失没有下降',26)
text(40,84,'WikiText-2  ·  8 个主题  ·  12 个种子配对  ·  每层将权重改动最大的 64 个 FFN 通道视为重点路径',15)
text(40,145,'重点更新路径的重合率',19)
text(557,145,'多尺度惯性减基线的损失差',19)
for j,(tag,col,name) in enumerate([('zero',base,'原始更新'),('multi',green,'多尺度惯性')]):
    y=180;x=62+170*j
    line(x,y,x+26,y,col,6);text(x+35,y+5,name,14,col)
def val(o,t,k):return float(next(a[k] for a in load_rows('run_'+o) if a['tag']==t))
for j,(order,k,name) in enumerate([('local','reuse','连续，相邻步'),('local','reuse8','连续，隔 8 步'),('mixed','reuse','打散，相邻步'),('mixed','reuse8','打散，隔 8 步')]):
    y=230+j*70;text(40,y+6,name,14)
    for d,(t,col) in enumerate([('zero',base),('multi',green)]):
        p=val(order,t,k)
        v=y+d*20-10;u=165+p*342
        line(165,v,u,v,col,13);text(u+8,v+5,f'{p:.1%}',14,col)
xx=lambda v:794+v*40500
text(558,184,'低于零表示改善，横线为配对 95% 区间',14)
for v in [-.002,0,.002,.004]:
    line(xx(v),211,xx(v),466,grid if v else ink)
    text(xx(v),492,f'{v:.3f}',13,ink,'middle')
for i,(order,k,name) in enumerate([('local','auc','连续曲线'),('mixed','auc','打散曲线'),('local','terminal','连续终测'),('mixed','terminal','打散终测')]):
    r=next(v for v in load_rows('run_paired') if v['order']==order and v['metric']==k and v['control']=='zero')
    y=239+i*65;text(557,y+5,name,15)
    a,m,b=[xx(float(r[l])) for l in ['lo','delta','hi']]
    line(a,y,b,y,rust,2);point(m,y,rust)
line(40,528,1040,528)
text(40,570,'固定权重与优化器，只替换近期统计来源时，同主题与异主题历史选出的首步重点通道有 97.32% 重合。',16)
svg.append('</g></svg>')
Path('inertia.svg').write_text('\n'.join(svg),encoding='utf8')
