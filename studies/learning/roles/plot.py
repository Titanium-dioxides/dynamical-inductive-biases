"""Paired cross-module graphs and functional intervention effects."""
from report import *
import xml.etree.ElementTree as et
def rows(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
graph=np.load('graphs.npz')['confirm']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1190" height="856" viewBox="0 0 1190 856"><rect width="100%" height="100%" fill="#f8fafc"/><g font-family="Microsoft YaHei, sans-serif">']
def txt(x,y,s,sz=15,c='#233751',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{sz}" text-anchor="{anchor}">{s}</text>')
def line(x,y,x2,y2,c='#d8e1eb',w=1):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')
def col(v):
    hue=[12,113,105] if v>=0 else [194,75,41]
    return '#'+''.join('%02x'%round(a+(b-a)*min(1.,abs(v))) for a,b in zip([238,242,247],hue))
txt(40,47,'不同训练阶段，哪些模块倾向于一起更新？',26)
txt(40,81,'6 层 Transformer  ·  独立复核的 4 个种子与 128 段文本  ·  同一样本上各分支输出探针梯度的余弦',16)
o=np.array(list(range(0,12,2))+list(range(1,12,2)))
for z,s in enumerate([0,3,5,8]):
    x=56+z*287;y=164
    mat=graph[s][o][:,o]
    txt(x+114,122,'第 '+str(steps[s])+' 步',18,anchor='middle')
    for j in range(12):
        label=('A' if j<6 else 'F')+str(1+j%6)
        txt(x+9.5+19*j,y-7,label,11,anchor='middle')
        txt(x-5,y+13+19*j,label,11,anchor='end')
        for i in range(12):
            color=col(mat[j,i]) if i!=j else '#c4cfd9'
            svg.append(f'<rect x="{x+19*i}" y="{y+19*j}" width="18.6" height="18.6" fill="{color}"/>')
    line(x+113.5,y,x+113.5,y+228,'white',2)
    line(x,y+113.5,x+228,y+113.5,'white',2)
txt(43,431,'A 为注意力，F 为前馈，数字为层号。主对角线为灰色，方格越绿代表同向性越强。',15)
for k in range(100):
    line(850+2.5*k,417,850+2.5*k,430,col((k-10)/89),2.6)
txt(837,430,'−0.1',12,anchor='end');txt(1109,430,'1.0',12)
line(40,463,1145,463)
def chart(x,title,data,groups,vals):
    txt(x,507,title,18)
    X=lambda j:x+62+j*53
    Y=lambda v:723-(v-vals[0])/(vals[-1]-vals[0])*159
    for v in vals:
        line(X(0),Y(v),X(8),Y(v),'#a3b5ca' if v==0 else '#dae4ec')
        txt(x+51,Y(v)+5,format(v,'.2f'),12,anchor='end')
    for j,t in enumerate(steps):txt(X(j),748,t,12,anchor='middle')
    for k,(name,series) in enumerate(zip(groups,data)):
        c=['#4673b6','#058273','#b66c2a'][k]
        line(x+34+k*158,537,x+54+k*158,537,c,3)
        txt(x+59+k*158,542,name,14,c)
        for j,v in enumerate(series):
            if j:line(X(j-1),Y(series[j-1]),X(j),Y(v),c,2.2)
            svg.append(f'<circle cx="{X(j)}" cy="{Y(v)}" r="3.6" fill="{c}"/>')
r=[a for a in rows('graph_stats') if a['split']=='confirm']
chart(42,'同类和异类模块间的平均余弦',[[float(a[k]) for a in r] for k in ['AA','FF','mixed']],['注意力间','前馈间','注意力与前馈'],[-.05,.2,.45,.7,.95])
r=rows('edits_by_type')
chart(625,'单独更新各分支后的选择性得分（8 个种子）',[[float(a['S']) for a in r if a['module']==k] for k in 'AF'],['注意力','前馈'],[-.35,-.25,-.15,-.05,0,.05])
txt(42,795,'横轴为训练步数，各检查点等距排列。右图得分为相关新句的迁移减去无关输入的串扰，负值表示串扰更大。',15)
txt(42,824,'左图与热图使用自然文本，右图使用随机事实。两类读数分别测量更新方向和学习后果。',14)
svg.append('</g></svg>')
Path('roles.svg').write_text('\n'.join(svg),encoding='utf8')
et.parse('roles.svg')
