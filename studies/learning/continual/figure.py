from obs_stats import *
def rows(p):
    with open(p+'.csv') as f:return list(csv.DictReader(f))
def draw():
    events=rows('events');val=rows('val_pairs')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="790" viewBox="0 0 1080 790"><rect width="1080" height="790" fill="#f7f9fc"/><g font-family="Microsoft YaHei, sans-serif">']
    ink='#1c3349';light='#d6e0eb';green='#007b70';red='#b35428';blue='#3c659f'
    def text(x,y,s,size=15,color=ink,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,a,b,c=light,w=1):
        svg.append(f'<path d="M{x} {y} L{a} {b}" stroke="{c}" stroke-width="{w}"/>')
    def dot(x,y,c,r=4):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
    text(45,51,'连续学习中，模块协同的起伏随训练逐渐减弱',26)
    text(45,84,'8 个种子，每个种子切换 7 次。纵轴为当前规则固定样本上 24 对跨层模块的梯度余弦均值。')
    for i,(title,c) in enumerate([('新编号和新映射',green),('只换编号',red),('继续旧规则',blue)]):
        left=60+i*210
        line(left,117,left+26,117,c,3);text(left+35,122,title,15,c)
    for j,(title,ids) in enumerate([('前两次切换',[1,2]),('中间两次切换',[3,4]),('最后三次切换',[5,6,7])]):
        x=lambda i:78+j*338+44*i
        y=lambda v:394-610*(v-.1)
        text(x(3),165,title,18,anchor='middle')
        for v in [.1,.2,.3,.4]:
            line(x(0),y(v),x(6),y(v))
            text(x(0)-9,y(v)+4,f'{v:.1f}',12,anchor='end')
        for i,t in enumerate(times):text(x(i),417,t if t!='end' else '段尾',13,anchor='middle')
        for b,c in [('stay',blue),('alias',red),('new',green)]:
            u=[np.mean([float(r['C']) for r in events if int(r['change']) in ids and r['branch']==b and r['t']==t]) for t in times]
            for i,v in enumerate(u):
                if i:line(x(i-1),y(u[i-1]),x(i),y(v),c,2.5)
                dot(x(i),y(v),c)
    text(540,446,'切换后更新步数（各测量点等距排列，段尾为 96–192 步）',14,anchor='middle')
    line(40,468,1040,468)
    text(44,509,'动态控制减各对照的综合损失差，负值表示动态更好',21)
    xx=lambda v:664+2200*v
    for v in [-.16,-.12,-.08,-.04,0,.04,.08]:
        line(xx(v),538,xx(v),703,light if v else ink,1 if v else 1.5)
        text(xx(v),725,f'{v:.2f}',12,anchor='middle')
    for i,(k,label) in enumerate([('base','标准网络'),('prev','固定 0.7374'),('half','固定 0.5'),('matched','同种子全程均值'),('yoked','跨种子回放')]):
        y=554+34*i
        r=next(r for r in val if r['method']=='up_high' and r['control']==k and r['metric']=='joint')
        a,v,b=[float(r[t]) for t in ['lo','mean','hi']]
        line(xx(a),y,xx(b),y,blue,2.5);dot(xx(v),y,green,5)
        text(60,y+5,label,16);text(1020,y+5,f'{v:+.4f}',16,anchor='end')
    text(48,764,'点为配对均值，线为双侧 95% t 区间。16 个独立训练流，跨种子回放按 8 对计算。全部区间均跨过零。',15)
    svg.append('</g></svg>')
    Path('continual.svg').write_text('\n'.join(svg),encoding='utf8')
if __name__=='__main__':draw()
