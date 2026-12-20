"""Plot verified aggregates and individual seed outcomes."""
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from pathlib import Path
if Path('C:/Windows/Fonts/msyh.ttc').exists():
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#94a9b4',
                     'xtick.color':'#475f70','ytick.color':'#475f70','text.color':'#14324a','axes.labelcolor':'#475f70',
                     'axes.titlecolor':'#14324a','ytick.major.size':0,'font.size':10})
def read(f,**kw):
    with open(f+'.csv') as handle:
        return [r for r in csv.DictReader(handle) if all(r[k]==str(v) for k,v in kw.items())]
def means(f,x,y,**kw):
    rows=read(f,**kw);xs=sorted(set(int(r[x]) for r in rows))
    return xs,np.array([np.mean([float(r[y]) for r in rows if int(r[x])==u]) for u in xs])
c=['#214367','#047966','#cc5421','#7851a9']
def frame(title,sub):
    f,axes=plt.subplots(2,2,figsize=(11,7.9))
    f.subplots_adjust(top=.805,hspace=.52,wspace=.19,bottom=.105,left=.075,right=.97)
    f.text(.066,.934,title,weight='bold',fontsize=18)
    f.text(.066,.885,sub,fontsize=10.4,color='#426277')
    for ax in axes.flat:
        ax.grid(axis='y',color='#dde7eb');ax.set_axisbelow(True)
    return f,axes.flat
def label(ax,title,xlabel):
    ax.set_title(title,loc='left',fontsize=12,pad=9,weight='bold')
    ax.set_xlabel(xlabel,labelpad=5)
def memory():
    f,axs=frame('扩大模型后，轮换惯性怎样影响学习？','3 个配对种子均值   /   仅用逐句预测训练   /   线型表示宽度，颜色表示协作关系惯性的更新方式')
    for i,(file,k,title) in enumerate([('memory','iid','A    新场景下一地点准确率（%）'),('memory','D','B    立即提问的归属优势（百分点）'),('gradient','history_ratio','C    跨事件梯度范数 / 完整梯度范数（%）'),('memory','D','D    训练结束后，归属优势随干扰变化（百分点）')]):
        ax=axs[i]
        for width,ls in [(64,'--'),(128,'-')]:
            for rule,n,j in [('linked','普通',1),('rotor','轮换',2)]:
                kw=dict(rule=rule,width=width)
                if file=='memory':kw.update(test='base',**({'age':49152} if i==3 else {'delay':0}))
                x,y=means(file,'delay' if i==3 else 'age',k,**kw)
                ax.plot(np.array(x)/(1 if i==3 else 1000),100*y,color=c[j],ls=ls,lw=2,marker='o',ms=3.8,label=f'{n} {width}')
        label(ax,title,'干扰事件数' if i==3 else '训练步数（千）')
        if i==0:ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper left')
        if i==3:ax.axhline(0,color='#8194a0',lw=.7)
    f.text(.07,.018,'归属优势 = 选对本人地点的比例 − 误选另一人地点的比例。C 为固定测试批次、三个前馈层的均值，不能按梯度贡献比例解读。',fontsize=9,color='#426277')
    f.savefig('learning.png',dpi=150)
def timing():
    f,axs=frame('旋转的时钟与选择性计数','9 个新种子   /   模 16 双任务监督   /   训练历史长度 0–47   /   每个模型在每层保留相同数量的状态值')
    for i,(k,title) in enumerate([('phase','A    时钟准确率（%）'),('count','B    指定事件计数准确率（%）'),('both','C    只改第一位，两个答案都正确（%）'),('count','D    长度 96–159 的计数结果，逐个种子（%）')]):
        ax=axs[i]
        for j,(rule,n) in enumerate([('orbit','固定旋转'),('learn','单门'),('bank','六门')]):
            if i<2:
                x,y=means('timing','lo',k,group='rep',test='base',rule=rule)
                ax.plot(range(3),y*100,lw=2,marker='o',ms=5,color=c[j],label=n)
                ax.set_xticks(range(3),['16–47','48–95','96–159'])
            elif i==2:
                x,y=means('first_bit','delay',k,rule=rule)
                ax.plot(range(len(x)),y*100,lw=2,marker='o',ms=4,color=c[j])
                ax.set_xticks(range(len(x)),[str(v) for v in x],fontsize=8.7)
            else:
                x,y=means('timing','seed',k,group='rep',test='base',rule=rule,lo=96)
                ax.scatter(np.arange(len(x))+.18*(j-1),y*100,color=c[j],s=21)
                ax.set_xticks(range(len(x)),[str(v) for v in x],fontsize=8)
        ax.set_ylim(-3,106)
        label(ax,title,'历史事件数' if i<3 else '随机种子')
        if i==0:ax.legend(frameon=False,loc='lower left',fontsize=9)
    f.text(.07,.018,'A、B、C 为均值。C 使用新的等概率二值输入，两个世界的第一位分别为 0 和 1，之后完全相同。D 保留每次独立训练的结果。',fontsize=9,color='#426277')
    f.savefig('timing.png',dpi=150)
if __name__=='__main__':memory();timing()
