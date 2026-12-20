"""Render the interim, pre-specified seed subset and the selected continuation separately."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

out=Path(__file__).resolve().parent
source=out/'manuscript/data'
def load(name):
    with (source/(name+'.csv')).open() as f:
        return {(int(r['seed']),int(r['step']),r['arm']):r for r in csv.DictReader(f)}
main, ext=load('ordered'),load('extension')
assert len(main)==270 and len(ext)==20
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#BBC7D0','text.color':'#172E43',
                     'xtick.color':'#455D70','ytick.color':'#455D70','axes.unicode_minus':False})
fig,axs=plt.subplots(1,3,figsize=(13.6,4.2),gridspec_kw={'width_ratios':[1,1,1]})
fig.subplots_adjust(left=.057,right=.984,top=.76,bottom=.19,wspace=.29)
colors=['#006C68','#3468B1','#B76817','#8B496D']
for ax,title,detail in zip(axs,['A   慢速惯性权重','B   跨批首句的地点预测','C   32 句干扰后的归属净优势'],
        ['6 个种子，各层平均','95101，训练时跨批全接续','95101，同一模型，两种历史']):
    ax.text(0,1.25,title,transform=ax.transAxes,fontsize=13,weight='bold')
    ax.text(0,1.12,detail,transform=ax.transAxes,color='#536B7A')
    ax.grid(axis='y',color='#E0E7EC',lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    ax.set_xlabel('训练步数（千步）',labelpad=7)
t=sorted(set(k[1] for k in main))
for arm,lab,c in zip(['carry','drop05','drop20','reset'],['0%','5%','20%','100%'],colors):
    w=np.array([[float(main[s,i,arm]['slow'])*100 for i in t] for s in range(95101,95107)])
    axs[0].plot(np.array(t)/1000,w.mean(0),marker='o',ms=3.8,lw=2,color=c,label='Drop '+lab)
    axs[0].scatter(np.full(6,t[-1]/1000),w[:,-1],s=16,facecolor='none',edgecolor=c,alpha=.65)
axs[0].set(xlim=(-6,410),xticks=[0,131,262,393],ylim=(0,100))
axs[0].yaxis.set_major_formatter(PercentFormatter(100))
axs[0].legend(loc='upper left',ncol=2,frameon=False,fontsize=8.5,columnspacing=.9,handlelength=1.4)
series=main|ext
u=sorted(set(k[1] for k in series))
for j,keys,labels in [(1,['carry_place','clear_place'],['保留痕迹','清空痕迹']),
                      (2,['n32','p32'],['自然历史人物互换','末尾四句换序'])]:
    ax=axs[j]
    ax.axvspan(393.216,608,color='#EDF3F7',zorder=-2)
    ax.text(490,.955,'续训',ha='center',va='top',transform=ax.get_xaxis_transform(),color='#536B7A',fontsize=9)
    for key,label,c in zip(keys,labels,[colors[0],colors[3]]):
        y=[float(series[95101,i,'carry'][key]) for i in u]
        ax.plot(np.array(u)/1000,y,marker='o',ms=4,lw=2,color=c,label=label)
    ax.set(xlim=(-8,608),xticks=[0,131,262,393,524,590])
    ax.legend(loc='upper left',frameon=False,fontsize=9)
axs[1].set_ylim(0,75)
axs[1].yaxis.set_major_formatter(PercentFormatter(100))
axs[2].set(ylim=(-.45,10.7),yticks=range(0,11,2),ylabel='百分点')
fig.savefig(out/'figure1.png',dpi=165)
