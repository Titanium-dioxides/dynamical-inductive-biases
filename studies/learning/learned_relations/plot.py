"""Plots based only on measured losses and edge coefficients."""
from analyze import ROOT, read, series, SEEDS, subset
import numpy as np

def draw():
    data=read('curves')+read('ablation')
    graph=read('relations')
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="694" viewBox="0 0 960 694">',
         '<rect width="100%" height="100%" fill="#fafbfc"/>',
         '<g font-family="Microsoft YaHei, sans-serif" fill="#243a4a">']
    def label(x,y,s,sz=14,align='start',color='#243a4a'):
        out.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{color}" text-anchor="{align}">{s}</text>')
    def line(points,color='#dde5e8',width=1):
        pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        out.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linejoin="round"/>')
    def legend(x,y,text,color):
        line([(x,y-4),(x+22,y-4)],color,3)
        label(x+30,y,text)
    teal='#007d70'
    orange='#c26021'
    blue='#4e68ad'
    gray='#82929e'
    label(44,40,'相对标准 AdamW 的泛化交叉熵变化',22)
    label(44,68,'8 个配对种子的均值 · 低于零表示改善')
    def curves(k):
        return np.array([series(subset(data,s,k),'gen') for s in SEEDS])
    baseline=curves('base')
    modes=['fixed','shuffled','matrix','learned']
    deltas=[(curves(k)-baseline).mean(axis=0) for k in modes]
    print('Gen delta at all grid points',np.round(deltas,5))
    x=lambda t:100+4.18*t
    low=min(-.06,np.floor(np.min(deltas)*50)*.02)
    high=max(.02,np.ceil(np.max(deltas)*50)*.02)
    y=lambda v:310-213*(v-low)/(high-low)
    for tick in np.arange(low,high+.001,.02):
        line([(x(0),y(tick)),(x(192),y(tick))], '#617889' if abs(tick)<.001 else '#dde5e8')
        label(87,y(tick)+5,f'{round(float(tick),3):.2f}' if abs(tick)>.0001 else '0.00',13,'end')
    for step in range(0,193,32):
        label(x(step),333,str(step),13,'middle')
    for i,(z,name,col) in enumerate(zip(deltas,['固定强度','打乱历史','仅矩阵系数','完整学习'],[orange,gray,blue,teal])):
        legend(448+i*118,57,name,col)
        line([(x(16*j),y(v)) for j,v in enumerate(z)],col,3 if col==teal else 2)
    label(500,357,'训练步数',14,'middle')
    label(44,406,'每个通道的关系强度',21)
    label(44,434,'同一行的正系数和、负系数绝对值和分别取平均。仅统计完整学习组。')
    legend(678,405,'共享方向',teal)
    legend(796,405,'差异方向',orange)
    for b,(block,name) in enumerate([('attn','注意力投影'),('ff','前馈投影')]):
        xx=lambda t:85+b*455+(t-12)*2.01
        yy=lambda v:624-v*187
        label(xx(102),471,name,16,'middle')
        for tick in [0,.2,.4,.6]:
            line([(xx(12),yy(tick)),(xx(192),yy(tick))])
            label(xx(12)-9,yy(tick)+4,f'{tick:.1f}',13,'end')
        for tick in [12,64,128,192]:
            label(xx(tick),648,str(tick),13,'middle')
        for key,col in [('positive',teal),('negative',orange)]:
            pts=[]
            for t in range(12,193,4):
                z=[r for r in graph if r['mode']=='learned' and int(r['step'])==t and r['block']==block]
                assert len(z)==8
                pts.append((xx(t),yy(series(z,key).mean())))
            line(pts,col,2.6)
    label(480,677,'训练步数',14,'middle')
    out.append('</g></svg>')
    (ROOT/'results.svg').write_text('\n'.join(out),encoding='utf-8')

if __name__=='__main__':
    draw()
