from plot import *
import csv
raw=np.load('runs/rep0/tracking.npz')['record']
fig,axes=plt.subplots(2,1,figsize=(10.5,6.3))
fig.subplots_adjust(top=.795,hspace=.31,bottom=.137,left=.08,right=.955)
fig.text(.071,.921,'门学会了分辨事件，模型何时才能数对？',weight='bold',fontsize=18)
fig.text(.071,.863,'单门模型，3 条完全复现的训练轨迹   /   固定的独立测试输入，历史长度 16–47   /   各层中区分度最高的门',fontsize=10.4,color='#426277')
for ax,k,title in zip(axes,[2,1],['A    门对两类事件的平均响应差绝对值','B    模 16 选择性计数准确率（%）']):
    for j in range(3):
        a=raw[:,1+3*j]
        ax.plot(a[:,3],a[:,k]*(100 if k==1 else 1),color=c[j],lw=1.8,marker='.',ms=5,label=str(91401+j))
    ax.grid(axis='y',color='#dde7eb');ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontsize=12,pad=8,weight='bold')
    ax.set_xticks(np.arange(0,8193,1024))
    ax.set_xlim(-80,8290)
    if k==2:ax.legend(ncol=3,frameon=False,loc='lower right',fontsize=9)
axes[1].set_xlabel('训练步数')
fig.text(.07,.026,'两个成功种子的门响应接近重合。91401 在第 4,096 步的计数准确率一度回落到约 50%，门仍能分清两类事件。',fontsize=9,color='#426277')
fig.savefig('tracking.png',dpi=150)
with open('tracking.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['age','seed','rule','phase','count','max_separation'])
    for a in raw:
        for j,(clk,cnt,sep,step) in enumerate(a):
            w.writerow([int(step),91401+j//3,('orbit','learn','bank')[j%3],clk,cnt,sep])
