"""Generate the local interim or FLD endpoint report from the recorded evaluations."""
import json,csv,time,sys
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
if (root/'retrieved/runs').exists():root=root/'retrieved'
names=dict(ema='普通惯性',fixed='固定倍频旋转',accumulate='累积旋转',relative='相对旋转',cosine='余弦门控',both='联合旋转')
tasks=dict(count32='条件计数',sum32='累加模 4',lookup='关联寻址')
def render():
    final=(root/'final.json').exists()
    tag='终点评估' if final else '阶段记录'
    path=root/('RESULTS.md' if final else 'INTERIM.md')
    rows={}
    for f in (root/'runs').glob('96*/eval_*.json'):
        t=int(f.stem[5:])
        x=json.loads(f.read_text(encoding='utf8'))
        assert x['n']==64 and x['arms']==list(names)
        rows.setdefault(t,[]).append(x['metrics'])
    if not rows:return
    if final:assert len(rows)==7 and min(map(len,rows.values()))==8
    last=max(rows)
    def get(t,k,i):
        return mean(r[k][i] for r in rows[t])
    out=[f'# 完整 Transformer 的条件旋转实验 · {tag}','',
        f'最后一次评估在第 {last:,} 步，包含 {len(rows[last])} 个种子。模型只接受合成故事的下一词训练。下表使用百分比，直接任务的四选一机会水平为 25%。','']
    if not final:out+=['当前为部分数据，后续种子尚未汇齐。早期波动不能判定能力涌现。','']
    else:
        result=json.loads((root/'final.json').read_text())
        for key,label in tasks.items():
            x=result[key]
            stable='通过' if x['stable'] else '未通过'
            advantage='通过' if x['advantage'] else '未通过'
            out+=[f"- {label}（{names[x['arm']]}）平均 {x['average']:.2f}%，稳定行为判据{stable}，旋转优势判据{advantage}。"]
        out+=['']
    def table(title,fields):
        out.extend(['## '+title,'','|组别|'+'|'.join(fields.values())+'|','|---|'+'---:|'*len(fields)])
        for i,name in enumerate(names.values()):
            out.append('|'+name+'|'+'|'.join(f'{get(last,k,i):.2f}' for k in fields)+'|')
        out.append('')
    table('原语言输出头直接作答',dict(count8='计数 8 步',count32='计数 32 步',sum8='累加 8 步',sum32='累加 32 步',lookup0='立即寻址',lookup='干扰后寻址'))
    table('关闭机制与换角干预',dict(count32_off='关闭后计数',sum32_off='关闭后累加',lookup_off='关闭后寻址',lookup_query_roll='错角后原键命中',lookup_query_roll_alternate='错角后替代键命中'))
    table('不限候选的全词表命中率',dict(count32_free='计数',sum32_free='累加',lookup_free='寻址'))
    table('线性探针在独立新流的第 33–64 步',dict(count_far='计数',sum_far='累加',clock_far='时钟模 16',parity_far='奇偶'))
    out+=['探针只测试信息能否被额外线性读出，不能说明模型会主动运算。时钟和奇偶机会水平分别为 6.25% 和 50%。','',
          '## 预定主读数随训练变化','','|步数|种子|累积组计数|累积组累加|相对组寻址|','|---:|---:|---:|---:|---:|']
    for t in sorted(rows):
        out.append(f'|{t:,}|{len(rows[t])}|'+ '|'.join(f'{get(t,k,i):.2f}' for k,i in [('count32',2),('sum32',2),('lookup',3)])+'|')
    out+=['','计数和累加测试在评估时提供八个演示，要求把结果映射到随机地点。寻址涉及四个人物，训练故事仅有两人。任务表现受演示理解和分布变化影响。阴性结果的解释限于本轮架构、数据、训练量与测试设计。']
    if final:
        out+=['','## 终点配对检验','','|任务|对照|差值（百分点）|95% 区间|Holm p|','|---|---|---:|---:|---:|']
        with (root/'contrasts.csv').open() as f:
            for r in csv.DictReader(f):
                ref={'ema':'普通惯性','off':'自身关闭','chance':'机会水平'}[r['against']]
                out.append(f"|{tasks[r['outcome']]}|{ref}|{float(r['mean']):+.2f}|[{float(r['lo']):.2f}, {float(r['hi']):.2f}]|{float(r['holm']):.4f}|")
        out+=['','单项配对 t 区间。对机会水平的三项检验和对照的六项检验分别做 Holm 校正。']
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(out)+'\n',encoding='utf8')
    tmp.replace(path)
    print(path,last,flush=True)
    return final
if __name__=='__main__':
    if '--finish' in sys.argv:
        while not (root/'final.json').exists():
            if list((root/'jobs').glob('*.failed')):sys.exit('see failed job')
            if not Path('/proc/'+sys.argv[-1]).exists():sys.exit('worker stopped without final summary')
            time.sleep(30)
    render()
