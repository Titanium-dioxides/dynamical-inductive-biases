"""Run after summarize.py --final. No remote dependencies."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
from matplotlib import font_manager
import numpy as np,csv
fonts={f.name for f in font_manager.fontManager.ttflist}
for name in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','DengXian','SimSun']:
    if name in fonts:
        plt.rcParams['font.sans-serif']=[name,'DejaVu Sans']
        break
plt.rcParams['axes.unicode_minus']=False
def read(f):
    with open(f+'.csv') as fp:return list(csv.DictReader(fp))
rs=[v for v in read('by_seed') if v['mode']=='native' and v['test']=='paired']
arms=['A','E','S','ROT','SHE','REF','MIX']
labels=['慢自适应','等权三尺度','单尺度','旋转','剪切','反射','混合分区']
colors=['#007872','#48516a','#bb4d16','#5976ce','#91439c','#887333','#bd366b']
steps=sorted({int(v['step']) for v in rs})
def batch(t,a,key='Y'):
    if t<32768:a='shared'
    y=[float(v[key]) for v in rs if v['arm']==a and int(v['step'])==t]
    assert len(y)==8
    return np.array(y)
fig,ax=plt.subplots(2,2,figsize=(13.4,8.7))
fig.subplots_adjust(left=.08,bottom=.115,right=.97,top=.79,hspace=.52,wspace=.25)
for main in ax.flat:
    main.spines[['top','right']].set_visible(False)
    main.spines[['left','bottom']].set_color('#abbbca')
    main.grid(axis='y',color='#e5ebef',lw=.9)
    main.axhline(0,ls=':',color='#8294a8',lw=.9)
    main.set_axisbelow(True)
    main.tick_params(colors='#36495b',length=3)
for i,a in enumerate(arms):
    for j,field in enumerate(('Y','D0')):
        axis=ax[0,j]
        avg=[batch(t,a,field).mean() for t in steps]
        axis.plot(np.array(steps)/1024,avg,color=colors[i],marker='o',markersize=3.2,lw=2,
                  label=labels[i],linestyle='-' if i<3 else '--')
    deltas=batch(131072,a)-batch(131072,'E')
    if a!='E':
        pos=[k for k in arms if k!='E'].index(a)
        axis=ax[1,1]
        axis.scatter(pos+np.linspace(-.15,.15,8),deltas,s=19,color=colors[i],alpha=.65)
        axis.plot([pos-.25,pos+.25],[deltas.mean()]*2,lw=3,color=colors[i])
    x=np.arange(7)
    ax[1,0].plot(x,[batch(131072,a,'D'+str(d)).mean() for d in [0,2,4,8,16,32,64]],
        lw=2,linestyle='-' if i<3 else '--',marker='o',markersize=3.2,color=colors[i])
for a in ax[0]:
    a.set_xticks([0,16,32,48,64,88,96,112,128])
    a.set_xlim(-1,129)
    a.set_xlabel('训练步数（×1,024）')
    a.axvspan(88,96,facecolor='#fbe9d9',zorder=-1)
    a.axvspan(96,128,facecolor='#e4f2ed',zorder=-1)
ax[1,0].set_xticks(np.arange(7),[0,2,4,8,16,32,64])
ax[1,0].set_xlabel('干扰句数（分档显示）')
ax[1,1].set_xticks(range(6),[v for i,v in enumerate(labels) if i!=1])
for a,t in zip(ax.flat,['主分数 · 平均 4、8、16 句干扰','立即询问 · 无干扰','最终表现 · 干扰长度','最终配对差 · 相对等权三尺度']):
    a.set_title(t,loc='left',fontsize=13,weight='bold',pad=10)
    a.set_ylabel('百分点')
fig.text(.056,.943,'在同一套惯性规则下继续训练，早期差异还在吗？',weight='bold',fontsize=19,color='#152a43')
fig.text(.056,.899,'3 层 Transformer   /   8 个配对种子   /   橙色区域为过渡期，绿色区域为统一条件下的共同训练',fontsize=11)
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.883),ncol=7,frameon=False)
fig.text(.056,.025,'归属差 = 答本人最新地点的比例 − 答成另一人地点的比例。右下图每个点为一个种子，横线为均值。',fontsize=10)
fig.savefig('growth.png',dpi=165,facecolor='white')
