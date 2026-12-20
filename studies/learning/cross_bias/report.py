"""Paired tests and plots for the two experiments, using CSV and NumPy only."""
from analyze import ROOT, read, save, LEVELS, summarize, arr
import numpy as np

NAMES={'digits':'手写数字','sort':'序列排序','recall':'键值检索'}


def table(prefix):
    pairs=read(prefix+'paired')
    means=read(prefix+'means')
    for z in means:
        assert float(z['reached'])==1.
    print(prefix,'task width mode control   AUC%  nBetter CIexcl0    samples%    ms_to_hit%   train%    time_auc%   final_acc(pp)')
    lines=[]
    for r in pairs:
        if r['metric']!='auc':continue
        labels=['task','width','mode','control']
        idf={k:r[k] for k in labels}
        z={a['metric']:a for a in pairs if all(a[k]==v for k,v in idf.items())}
        row={**idf}
        for k in ['auc','samples','hit_seconds','seconds','wall_auc']:
            row[k+'_pct']=float(z[k]['relative'])
            row[k+'_wins']=int(z[k]['lower'])
            row[k+'_excludes_zero']=int(float(z[k]['lo'])*float(z[k]['hi'])>0)
        row['exact_pp']=100*float(z['exact']['delta'])
        lines.append(row)
        print(*idf.values(),round(row['auc_pct'],2),row['auc_wins'],row['auc_excludes_zero'],
              *[round(row[k],2) for k in ('samples_pct','hit_seconds_pct','seconds_pct','wall_auc_pct','exact_pp')])
    save(prefix+'summary',lines)
    return lines


def draw(main,extra,lean=None):
    h=796 if lean is None else 1080
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}">',
       '<rect width="100%" height="100%" fill="#f8fafc"/>',
       '<g font-family="Microsoft YaHei, sans-serif" fill="#183145">']
    def text(x,y,msg,size=15,anchor='start',color='#183145',weight=400):
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{msg}</text>')
    def mark(x,y,r,k):
        delta=r[k+'_pct']
        good=delta<0
        fill=('#007b6d' if good else '#b34322') if abs(delta)>.001 else '#7a8994'
        opacity=.08+min(.19,abs(delta)*.012)
        p.append(f'<rect x="{x-82}" y="{y-21}" rx="4" width="164" height="32" fill="{fill}" opacity="{opacity}"/>')
        s=f'{delta:+.1f}%' if abs(delta)>.05 else '0.0%'
        text(x,y+1,s+(' *' if r[k+'_excludes_zero'] else ''),16,'middle',fill,600)
    text(36,44,'移植同一套梯度更新规则，学习效率如何变化？',25,weight=600)
    text(36,74,'相对各自标准 AdamW 的均值变化   /   绿色表示降低   /   * 表示配对差的 95% 区间不含零',15)
    for j,title in enumerate(['迁移策略','单系数分组版']):
        text(361+355*j,119,title,18,'middle',weight=600)
    for j,label in enumerate(['曲线损失','训练耗时','曲线损失','训练耗时']):
        text(272+178*j,150,label,15,'middle')
    text(82,150,'任务',15,'middle')
    text(155,150,'宽度',15,'middle')
    text(972,119,'单系数版',18,'middle',weight=600)
    text(972,150,'达标样本数',15,'middle')
    for i,task in enumerate(NAMES):
        for j,d in enumerate(['48','96']):
            y=187+42*(2*i+j)
            text(82,y,NAMES[task],16,'middle')
            text(155,y,d,15,'middle')
            for l,m in enumerate(['transfer','tile']):
                r=next(a for a in main if a['task']==task and a['width']==d and a['mode']==m and a['control']=='base')
                for k,key in enumerate(['auc','seconds']):mark(272+178*(2*l+k),y,r,key)
            mark(972,y,r,'samples')
    p.append('<path d="M35 442 H1045" stroke="#bccad2"/>')
    text(36,484,'合并 Q、K、V 投影之后',22,weight=600)
    text(36,513,'新种子，宽度 48。前三列与原始模型比较，最后两列与只合并投影的模型比较。',15)
    for j,title in enumerate(['曲线损失','训练耗时','达标样本数','曲线损失','训练耗时']):
        text(272+176*j,553,title,15,'middle')
    for i,task in enumerate(NAMES):
        y=594+43*i
        text(92,y,NAMES[task],16,'middle')
        for j,(base,key) in enumerate([('base','auc'),('base','seconds'),('base','samples'),
                                       ('packed','auc'),('packed','seconds')]):
            r=next(a for a in extra if a['task']==task and a['mode']=='fast' and a['control']==base)
            mark(272+176*j,y,r,key)
    if lean is not None:
        p.append('<path d="M35 710 H1045" stroke="#bccad2"/>')
        text(36,751,'前馈层从 192 缩到 128，保留单系数更新',22,weight=600)
        text(36,780,'新种子，宽度 96。前三列与原始模型比较，最后两列与合并投影且缩小前馈层的无偏置模型比较。',15)
        for j,title in enumerate(['曲线损失','训练耗时','达标样本数','曲线损失','训练耗时']):
            text(272+176*j,820,title,15,'middle')
        for i,task in enumerate(NAMES):
            y=861+43*i
            text(92,y,NAMES[task],16,'middle')
            for j,(base,key) in enumerate([('base','auc'),('base','seconds'),('base','samples'),
                                           ('narrow','auc'),('narrow','seconds')]):
                r=next(a for a in lean if a['task']==task and a['mode']=='lean' and a['control']==base)
                mark(272+176*j,y,r,key)
    text(36,h-57,'曲线损失为 160 步内留出集交叉熵的梯形平均。各项均用 8 个配对种子，区间未做多重比较校正。',14)
    text(36,h-31,'达标样本数按每 4 步观测，包含重复呈现。耗时仅为本机单线程训练时间，排除评估。',14)
    p.append('</g></svg>')
    (ROOT/'comparison.svg').write_text('\n'.join(p),encoding='utf-8')


if __name__=='__main__':
    summarize('fast_curves',('base','packed','fast','opposite'),range(9301,9309),
              [(task,48) for task in LEVELS],stem='fast_')
    draw(table(''),table('fast_'),table('lean_') if (ROOT/'lean_means.csv').exists() else None)
