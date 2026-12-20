"""Two event-level curves, using the main test only."""
import csv
from pathlib import Path
rows=list(csv.DictReader(open('estimates.csv')))
d={(int(r['age']),int(r['delay']),r['mode']):r for r in rows if r['task']=='order' and r['metric']=='D' and r['test']=='intact'}
a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 505" width="1100" height="505" role="img" aria-label="近期关系辨别优势随训练增加，随干扰减少。">','<rect width="1100" height="505" rx="18" fill="#f5f8fa"/>','<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#14334b">']
def label(x,y,t,size=15,anchor='start',weight=400):
    a.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{t}</text>')
def line(x,y,u,v,color='#d6e2e9',w=1):
    a.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{w}"/>')
label(32,43,'模型逐渐学会区分新旧关系，优势只持续几句',26,weight=700)
label(32,75,'纵轴为答对新物品的比例减去答成旧物品的比例（百分点）')
palette={'equal':'#8c64a6','single':'#c45521','adaptive':'#007468'}
for i,(mode,n) in enumerate(zip(palette,['三尺度等权','固定单尺度','自适应三尺度'])):
    x=638+i*144
    line(x,68,x+20,68,palette[mode],4)
    label(x+28,73,n,14)
for i,(title,items) in enumerate([('训练步数 · 固定两句干扰',[256,1024,4096,12288,24576]),('干扰句数 · 训练 24,576 步后',[0,1,2,4,8,16,32])]):
    x0=80+535*i
    a.append(f'<rect x="{x0-58}" y="100" width="520" height="336" rx="13" fill="white"/>')
    label(x0-34,136,title,18,weight=700)
    y=lambda v:383-215*v
    for g in range(0,101,25):
        h=y(g/100)
        line(x0,h,x0+424,h,'#9eb2bf' if g==0 else '#d6e2e9')
        label(x0-12,h+5,g,14,'end')
    for mode,color in palette.items():
        dots=[]
        for j,k in enumerate(items):
            x=x0+j*424/(len(items)-1)
            if mode=='equal':label(x,414,f'{k:,}',14,'middle')
            r=d[k,2,mode] if i==0 else d[24576,k,mode]
            v=y(float(r['mean']))
            dots.append((x,v))
            if mode=='adaptive':
                l,u=y(float(r['lo'])),y(float(r['hi']))
                for r1,r2 in [(l,l),(u,u)]:line(x-5,r1,x+5,r2,color,1.5)
                line(x,l,x,u,color,1.5)
        coords=' '.join(f'{x:.2f},{v:.2f}' for x,v in dots)
        dash='6 4' if mode=='equal' else 'none'
        a.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}" stroke-linejoin="round"/>')
        for x,v in dots:a.append(f'<circle cx="{x}" cy="{v}" r="4" fill="{color}" stroke="white"/>')
label(32,470,'每点为 12 个种子的均值。绿线误差棒为逐点 95% t 区间。普通 Transformer 的差值恒为零。横轴按测试点等距排列。',15)
a.append('</g></svg>')
Path('curves.svg').write_text(''.join(a),encoding='utf-8')
