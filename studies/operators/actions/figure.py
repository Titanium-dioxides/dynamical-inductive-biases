from analyze import read,base,arms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
font=next((p for p in ['C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'] if __import__('os').path.exists(p)),None)
if font:fm.fontManager.addfont(font)
navy='#142C43'; green='#097960'; orange='#C65C31'; light='#98aec2';blue='#3667a4'
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name() if font else 'sans-serif','font.size':10,'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':'#dce3e9','xtick.color':navy,'ytick.color':navy})
d={(r['task'],r['condition'],r['arm']):float(r['mean_percent']) for r in read('summary.csv')}
f,ax=plt.subplots(2,2,figsize=(13.4,8.8))
f.subplots_adjust(left=.085,right=.96,bottom=.12,top=.81,wspace=.30,hspace=.54)
f.text(.04,.935,'旋转惯性能帮模型做什么？',size=21,weight='bold')
f.text(.04,.88,'6 个冻结语言模型  /  第四层 6 对协作通道  /  百分比为各模型等权平均',size=11,color='#50647b')
def style(a,title,h=False):
    a.set_title(title,loc='left',fontsize=13,pad=13,weight='bold')
    a.spines[['top','right','left','bottom']].set_visible(False)
    a.tick_params(length=0,pad=6)
    a.set_axisbelow(True)
    a.grid(axis='x' if h else 'y',color='#e1e8f0',lw=.8)
    (a.set_xlim if h else a.set_ylim)(0,105)
    (a.set_xticks if h else a.set_yticks)([0,25,50,75,100],['0','25','50','75','100%'])
a=ax[0,0];style(a,'A   冻结探针  /  第 1–48 步的可读信息')
sel=arms[:5];x=np.arange(5)
for t,label,offset,c in [('clock16','时钟模 16',-.18,blue),('parity','步数奇偶',.18,orange)]:
    h=[d['probe_'+t,'1',s] for s in sel]
    bars=a.bar(x+offset,h,.34,color=c,label=label)
    a.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
a.set_xticks(x,['普通衰减','固定旋转','剪切','反射','混合'])
a.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
a=ax[0,1];style(a,'B   有监督累加模 4  /  训练只见第 1–16 步')
x=np.arange(4)
a.axvspan(-.25,1.5,color='#ecf3fb')
a.axhline(25,ls=':',color=light)
for s,c,n in [('upper',green,'累积转角'),('ema',light,'普通衰减'),('relative',orange,'相对转角')]:
    h=[d['sum4',str(i)+'_normal',s] for i in (1,5,17,33)]
    a.plot(x,h,color=c,lw=2,marker='o',label=n)
    if s=='upper':
        for i,v in enumerate(h):a.text(i,v-11,f'{v:.1f}',ha='center',color=c)
a.set_xticks(x,['1–4','5–16','17–32','33–64'])
a.legend(ncol=3,loc='lower left',frameon=False,fontsize=9)
a=ax[1,0];style(a,'C   限制写入内容后的查表  /  四个键')
x=np.arange(4)
for cond,c,n,off in [('clean',green,'新表',-.18),('rewrite',light,'覆盖旧表',.18)]:
    vals=[d['isolated',cond+'_normal',s] for s in ('ema','upper','scalar_gate','relative')]
    a.bar_label(a.bar(x+off,vals,.34,color=c,label=n),fmt='%.1f',fontsize=8,padding=2)
a.set_xticks(x,['普通衰减','累积转角','标量门控','相对转角'])
a.legend(loc='upper left',frameon=False,fontsize=9)
a=ax[1,1];style(a,'D   只改查询角度  /  预测是否跟着改变？',True)
for j,(arm,n) in enumerate([('relative','相对转角'),('scalar_gate','标量门控'),('upper','累积转角')]):
    v=d['redirect_lookup','0_after_alternative',arm]
    a.barh(2-j,v,height=.52,color=[green,blue,light][j])
    a.text(v-2,2-j,f'{v:.1f}%',color='white',va='center',ha='right',weight='bold')
a.set_yticks([2,1,0],['相对转角','标量门控','累积转角'])
a.set_xlabel('回答转向另一键的比例（只统计两键值不同的查询）',labelpad=8)
f.text(.04,.032,'A 只训练线性探针。B–D 训练小型任务网络。C、D 的值通路无法直接读取键。未对语言模型本身做数学微调。',size=10,color='#50647b')
f.savefig(base/'actions.png',dpi=155)
f.savefig(base/'check.png',dpi=80)

