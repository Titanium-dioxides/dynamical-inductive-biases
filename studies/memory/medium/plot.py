import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from paired_audit import *
fonts={f.name for f in fm.fontManager.ttflist}
for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','DengXian','SimSun'):
    if f in fonts:
        plt.rcParams['font.sans-serif']=[f,'DejaVu Sans']
        break
plt.rcParams['axes.unicode_minus']=False
ink='#142f49';teal='#006d69';rust='#b64825'
fig=plt.figure(figsize=(13.1,8),layout=None)
gs=fig.add_gridspec(2,3,left=.065,right=.965,bottom=.115,top=.815,hspace=.56,wspace=.35)
fig.text(.03,.93,'长训后，各层的时间偏好拉开了，记忆仍然短暂',fontsize=20,weight='bold',color=ink)
fig.text(.03,.875,'中型 Transformer   /   8 个配对种子   /   上排在分化期结束时测量，下排在统一规则并继续训练 32,768 步后测量',fontsize=11,color=ink)
def title(a,x):a.set_title(x,loc='left',fontsize=12.5,pad=11,color=ink,weight='bold')
x=profile('main')[:8];y=profile('long')
for i,(mat,label) in enumerate([(x,'普通训练 · 慢速权重 (%)'),(y,'延长训练 · 慢速权重 (%)')]):
    a=fig.add_subplot(gs[0,i])
    a.imshow(mat,aspect='auto',cmap='GnBu',vmin=0,vmax=1)
    for (r,c),v in np.ndenumerate(mat):
        a.text(c,r,str(round(100*v)),fontsize=9,color='white' if v>.65 else ink,ha='center',va='center')
    a.set_yticks(range(8),range(94101,94109),fontsize=8)
    a.set_xticks(range(6),['L'+str(k) for k in range(1,7)])
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=5)
    title(a,label)
def axes(i,j,lab):
    a=fig.add_subplot(gs[i,j]);title(a,lab)
    a.spines[['top','right','left']].set_visible(False)
    a.spines['bottom'].set_color('#bdc9d3')
    a.tick_params(length=0,pad=5,colors=ink)
    a.set_axisbelow(True);a.grid(axis='y',color='#dae0e6',lw=.8)
    return a
def paired(a,u,v):
    for p,q in zip(u,v):
        a.plot([0,1],[p,q],'-o',color=teal if q>p else rust,lw=1.2,alpha=.6,ms=4)
    a.plot([0,1],[u.mean(),v.mean()],'-s',color=ink,lw=3,ms=6)
    a.set_xticks([0,1],['普通训练','延长训练'])
    a.set_xlim(-.23,1.23)
a=axes(0,2,'每个模型的层间标准差（百分点）')
paired(a,x.std(1)*100,y.std(1)*100)
a=axes(1,0,'功能选择性差值 A − E（百分点）')
sel=lambda tag,t,arm:table('mechanism','selectivity',tag=tag,step=t,arm=arm)[:8,0]
effect=lambda tag,t:sel(tag,t,'A')-sel(tag,t,'E')
paired(a,effect('main',131072),effect('long',196608))
a.axhline(0,color='#788f9f',lw=1,ls='--')
a=axes(1,1,'自适应组归属差（百分点）')
for tag,c,text in [('main',ink,'普通训练'),('long',teal,'延长训练')]:
    v=scores(tag,'A','D0 D2 D4 D8 D16 D32 D64')[:8].mean(0)
    a.plot(range(7),v,'o-',label=text,color=c,ms=4)
a.set_xticks(range(7),[0,2,4,8,16,32,64]);a.set_xlabel('干扰句数（分档）');a.legend(frameon=False)
a=axes(1,2,'自适应组主分数 Y（百分点）')
paired(a,scores('main','A')[:8,0],scores('long','A')[:,0])
fig.text(.032,.024,'连线图中每条细线对应一个种子，深色粗线为均值。A 为慢自适应组，E 为等权三尺度组。Y 为 4、8、16 句干扰后归属差的平均值。',fontsize=10,color=ink)
fig.savefig('medium.png',dpi=150)
