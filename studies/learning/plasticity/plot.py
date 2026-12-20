"""Draw mean within-seed change in gen CE, separately for the two cohorts."""
from report import ROOT,read,grouped,interval
import numpy as np
p=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 492" width="920" height="492">',
   '<rect width="100%" height="100%" fill="#f8fafb"/>',
   '<g font-family="Microsoft YaHei, sans-serif" fill="#203345">']
def label(x,y,s,sz=14,anchor="start",color="#203345"):
    p.append(f'<text x="{x}" y="{y}" font-size="{sz}" text-anchor="{anchor}" fill="{color}">{s}</text>')
label(38,40,"相对各自 AdamW 基线的泛化交叉熵变化",22)
label(38,68,"负值表示改善   /   每组 8 个配对种子   /   阴影为逐点 95% 配对 t 区间",14)
X=lambda j:92+64*j
Y=lambda t:294-2700*t
for t in [.07,.05,.03,.01,0,-.01,-.03,-.05]:
    y=Y(t)
    p.append(f'<path d="M92 {y} H860" stroke="{("#506778" if t==0 else "#dae3e8")}"/>')
    label(80,y+5,f"{t:.2f}",13,'end')
for i in range(0,13,2):label(X(i),457,str(256*i),13,'middle')
label(476,482,"已用训练样本数",14,'middle')
for prefix,arm,color,name,lx in [("","dynamic","#b84c26","主实验 · 增强共同方向",410),
                               ("extra_","contrast","#007d75","追加实验 · 增强差异方向",640)]:
    groups=grouped(read(prefix+"curves"),['seed','arm'])
    z=np.array([[float(r["gen"])-float(b["gen"]) for r,b in zip(v,groups[s,"independent"])]
                for (s,a),v in groups.items() if a==arm])
    assert z.shape==(8,13)
    mean,lo,hi=np.array([interval(a) for a in z.T]).T
    print(arm,mean,lo.min(),hi.max())
    def path(vals,reverse=False):
        pts=[f"{X(j)},{Y(t):.2f}" for j,t in enumerate(vals)]
        return " ".join(pts[::-1] if reverse else pts)
    p.append(f'<polygon points="{path(lo)} {path(hi,True)}" fill="{color}" opacity=".13"/>')
    p.append(f'<polyline points="{path(mean)}" fill="none" stroke="{color}" stroke-width="3"/>')
    for j,t in enumerate(mean):p.append(f'<circle cx="{X(j)}" cy="{Y(t)}" r="3" fill="{color}"/>')
    label(lx,40,name,15,color=color)
p.append("</g></svg>")
(ROOT/"learning.svg").write_text("\n".join(p),encoding="utf-8")
