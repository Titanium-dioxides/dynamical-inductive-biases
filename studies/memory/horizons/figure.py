"""Plot three exploratory frozen checks with shared axes."""
from pathlib import Path
import csv

def load(file):
    return list(csv.DictReader(open(file+'.csv')))
data=load('content')
stress=load('stress')
def series(i,k):
    if i<2:
        metric=['locations','binding'][i]
        rows=[r for r in data if r['method']=='adaptive' and r['age']=='49152' and r['kind']==k and r['metric']==metric]
        return sorted(rows,key=lambda r:int(r['delay']))
    return sorted([r for r in stress if r['method']=='adaptive' and r['kind']==k and r['metric']=='locations' and r['scenario']=='revision'],key=lambda r:int(r['step']))
a=['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="474" viewBox="0 0 1150 474"><rect width="1150" height="474" rx="12" fill="#f1f5f6"/>','<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#183649">']
def label(x,y,t,size=15,anchor='start',weight=400):
    a.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')
def line(x,y,u,v,color='#dbe6eb',width=1):
    a.append(f'<path d="M{x},{y}L{u},{v}" stroke="{color}" stroke-width="{width}"/>')
label(27,41,'同一段经历，三种记忆测试',25,weight=700)
label(27,72,'自适应三尺度模型训练 49,152 步后，冻结全部参数。纵轴为配对辨别优势（百分点）。',15)
colors=['#b54c1b','#336ab0','#007465']
for j,(txt,c) in enumerate(zip(['到访地','工作地','居住地'],colors)):
    x=796+111*j
    line(x,37,x+21,37,c,4)
    label(x+29,42,txt)
for i,title in enumerate(['哪些地点仍然相关？','能否分清两人各在哪里？','能否改成新地点？']):
    left=20+i*377
    a.append(f'<rect x="{left}" y="93" width="356" height="303" rx="12" fill="white"/>')
    label(left+18,125,title,18,weight=700)
    label(left+18,149,['两人当前地点集合 vs. 另一组','本人的地点 vs. 另一人的地点','新地点集合 vs. 原地点集合'][i],14)
    vals=[0,2,8,16,32] if i<2 else [1,2,4]
    lower=min(-5, min(float(x['mean'])*100 for k in ['visit','work','home'] for x in series(i,k)))
    bottom=-10 if lower>=-10 else (-50 if lower>=-50 else -100)
    Y=lambda v:334-(v-bottom)*162/(100-bottom)
    X=lambda j:left+54+276*j/(len(vals)-1)
    for tick in ([0,25,50,75,100] if bottom==-10 else list(range(bottom,101,50))):
        y=Y(tick)
        line(left+54,y,left+330,y,'#9bb0bb' if not tick else '#dfebef')
        label(left+43,y+4,tick,13,'end')
    for j,v in enumerate(vals):label(X(j),354,v,14,'middle')
    label(left+178,382,'新增干扰句数' if i<2 else '更正轮数，每轮两句',14,'middle')
    for k,c in zip(['visit','work','home'],colors):
        rows=series(i,k)
        assert len(rows)==len(vals)
        pts=[(X(j),Y(float(r['mean'])*100)) for j,r in enumerate(rows)]
        coords=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        a.append(f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="3" stroke-linejoin="round"/>')
        for x,y in pts:a.append(f'<circle cx="{x}" cy="{y}" r="4.2" fill="{c}" stroke="white"/>')
label(25,427,'前两项在读入 64 句后加入其他类型的干扰句。第三项从相同前缀重新开始，负值表示偏向旧地点。',15)
label(25,452,'8 个种子均值，横轴按测试点等距排列。三项均为补充测试。置信区间见交互页。',14)
a.append('</g></svg>')
Path('horizons.svg').write_text(''.join(a),encoding='utf-8')
