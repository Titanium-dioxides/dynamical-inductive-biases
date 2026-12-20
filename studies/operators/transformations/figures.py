import csv
from pathlib import Path
import numpy as np
from summarize import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
if Path('C:/Windows/Fonts/msyh.ttc').exists():font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
ink='#19364a';teal='#027861';orange='#bc4b1f';blue='#375bb0';purple='#7a469b';grey='#687d87'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b6c3cb',
'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink,'axes.labelcolor':ink,'ytick.major.size':0})
def heat(ax,mat,xlabels,ylabels):
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(mat,cmap=LinearSegmentedColormap.from_list('result',['#f2f5f7','#d8e8eb','#8dd4c6','#006557']),vmin=0,vmax=100,aspect='auto')
    for i,row in enumerate(mat):
        for j,x in enumerate(row):
            ax.text(j,i,f'{x:.1f}',ha='center',va='center',color='white' if x>83 else ink,fontweight='bold',fontsize=11)
    ax.set_yticks(range(len(ylabels)),ylabels)
    ax.set_xticks(range(len(xlabels)),xlabels)
    ax.tick_params(axis='x',top=True,bottom=False,labeltop=True,labelbottom=False,length=0,pad=8)
    ax.set_xticks(np.arange(len(xlabels)+1)-.5,minor=True)
    ax.set_yticks(np.arange(len(ylabels)+1)-.5,minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',lw=3)
    ax.spines['bottom'].set_visible(False)
def row(rule,age,n=256):
    return get('scores','more parity mod4 order both',rule=rule,age=age,mode='base',n=n).mean(0)*100
def matrix():
    f,(a,b)=plt.subplots(2,1,figsize=(9.4,8.3))
    f.subplots_adjust(top=.79,bottom=.115,left=.235,right=.965,hspace=.44)
    f.text(.057,.938,'相同的状态预算，不同的动作擅长什么？',fontsize=18,weight='bold')
    f.text(.057,.889,'训练长度 1–32，测试长度 256   /   9 个配对种子   /   表中为准确率均值（%）',fontsize=10,color=grey)
    header=['数量比较','A 的奇偶','A 模 4','顺序奇偶','AB / BA 双对']
    heat(a,[row(r,4096) for r in BASE],header,['指数平均','剪切','旋转','正交反射','斜轴反射','斜轴，冻结门表'])
    heat(b,[row(r,1536) for r in MIX],header,['三种动作各占 1/3','斜轴换成正交','剪切换成正交','正交换成斜轴','正交换成旋转','三种动作，冻结门表'])
    f.text(.057,.82,'单一动作   ·   4,096 步',weight='bold',fontsize=10.5)
    f.text(.057,.421,'混合动作   ·   1,536 步',weight='bold',fontsize=10.5)
    f.text(.057,.063,'前四列用随机序列。最后一列要求两条仅交换开头 AB 与 BA 的序列都答对，不能用 50% 作基线。',color=grey,fontsize=9.3)
    f.text(.057,.033,'两批训练预算不同，优先比较同一组内的结果。斜轴反射组合使用两条夹角为 45° 的反射轴。',color=grey,fontsize=9.3)
    f.savefig('actions.png',dpi=160)
def detail():
    f,(a,b)=plt.subplots(1,2,figsize=(11.2,4.9))
    f.subplots_adjust(top=.73,bottom=.20,left=.067,right=.976,wspace=.22)
    f.text(.055,.909,'能否把第一次的差别保留到第 1,024 个事件？',fontsize=17,weight='bold')
    f.text(.055,.838,'混合组，9 个种子均值   /   每个长度 384 对测试   /   每对输入的后续事件逐项相同',color=grey)
    for ax,col,k,lab in [(a,'scores','both','A    首两个事件交换次序'),(b,'near_tie','both','B    首个事件改变数量胜负')]:
        ax.set_title(lab,loc='left',pad=10,fontsize=12,weight='bold')
        ax.set_ylim(-4,105)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dce5e8')
        ax.set_xlabel('总事件数')
        for rule,name,color,ls in [('three','三种混合',teal,'-'),('without_order','去掉斜轴',orange,'--'),('without_shear','去掉剪切',blue,':'),('three_frozen','冻结门表',grey,'-.')]:
            kw=dict(rule=rule)
            if col=='scores':kw.update(age=1536,mode='base')
            data=read(col,**kw)
            xs=sorted(set(int(r['n']) for r in data))
            y=[100*np.mean([float(r[k]) for r in data if int(r['n'])==v]) for v in xs]
            ax.plot(range(len(xs)),y,lw=2.2,marker='o',ms=4,color=color,ls=ls,label=name)
            ax.set_xticks(range(len(xs)),xs)
    a.set_ylabel('两条都答对（%）')
    f.legend(*a.get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False,bbox_to_anchor=(.5,.012))
    f.savefig('pairs.png',dpi=160)
if __name__=='__main__':matrix();detail()
