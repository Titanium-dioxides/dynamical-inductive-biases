"""Recompute all benchmark comparisons and draw the gate/learning curves."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ['base', 'always', 'delayed', 'adaptive']
SEEDS = range(6301, 6309)


def read(stem):
    with (ROOT / (stem + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def save(stem, rows):
    with (ROOT / (stem + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(x):
    width = 2.364624 * x.std(ddof=1) / np.sqrt(8)
    return x.mean(), x.mean() - width, x.mean() + width


def summarize():
    curves = read('curves')
    gates = read('gates')
    assert len(curves) == 32 * 13 and len(gates) == 24 * 23 * 2
    records, scores, trajectories = [], {}, {}
    for mode in MODES:
        ys = []
        for seed in SEEDS:
            group = [r for r in curves if int(r['seed']) == seed and r['mode'] == mode]
            assert [int(r['step']) for r in group] == list(range(0,193,16))
            z = dict(seed=seed, mode=mode)
            for key in ['gen', 'dev']:
                a = np.array([float(r[key]) for r in group])
                if key == 'gen':
                    ys.append(a)
                z[key + '_auc'] = np.trapezoid(a, dx=1/12)
            for key in ['gen', 'dev', 'gen_tok', 'dev_tok', 'gen_exact', 'dev_exact', 'seconds']:
                z[key] = float(group[-1][key])
            records.append(z)
        trajectories[mode] = np.stack(ys)
        scores[mode] = {k: np.array([r[k] for r in records if r['mode'] == mode])
                        for k in list(z)[2:]}
        shared = dict(base=13, adaptive=2, delayed=5, always=1)[mode]
        np.testing.assert_array_equal(trajectories[mode][:, :shared], trajectories['base'][:, :shared])
    save('per_seed', records)
    means = [dict(mode=k, **{m: v.mean() for m, v in data.items()}) for k, data in scores.items()]
    save('means', means)
    diffs = []
    for a, b in [('adaptive','base'), ('adaptive','always'), ('adaptive','delayed'),
                 ('always','base'), ('delayed','base'), ('always','delayed')]:
        for key, z in scores[a].items():
            changes = z - scores[b][key]
            mean, lo, hi = interval(changes)
            diffs.append(dict(mode=a, control=b, metric=key, mean=mean, lo=lo, hi=hi,
                              lower=int((changes < 0).sum()), higher=int((changes > 0).sum())))
    save('paired', diffs)
    stats = []
    for step in range(9,193,8):
        rec = dict(start=step)
        for block in ['attention','ff']:
            part = [r for r in gates if r['mode']=='adaptive' and int(r['start'])==step and r['block']==block]
            assert len(part)==8
            rec[block] = np.mean([int(r['active'])/int(r['n']) for r in part])
        stats.append(rec)
    save('activation', stats)
    for z in means:
        print(z['mode'], *[round(x,6) for x in list(z.values())[1:]])
    for z in diffs:
        if z['metric'] == 'gen_auc' or z['mode']=='adaptive' and z['control']=='base':
            print(*z.values())
    draw(trajectories, stats)


def draw(curves, gates):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="640" viewBox="0 0 900 640">',
         '<rect width="100%" height="100%" fill="#f9fbfc"/>',
         '<g font-family="Microsoft YaHei, sans-serif" fill="#23374c">']
    def text(x, y, msg, color='#23374c', size=14, anchor='start'):
        p.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}">{msg}</text>')
    def line(points, color, width):
        xy = ' '.join(f'{x:.1f},{y:.1f}' for x,y in points)
        p.append(f'<polyline points="{xy}" stroke="{color}" stroke-width="{width}" fill="none"/>')
    def label(x,y,msg,color):
        line([(x,y-5),(x+22,y-5)],color,3)
        text(x+32,y,msg)
    text(38,38,'泛化损失相对标准 Transformer 的变化',size=21)
    text(38,65,'8 个配对种子的均值，负值代表改善')
    colors = ['#b46125','#536db0','#058170']
    delta = [(curves[k]-curves['base']).mean(axis=0) for k in MODES[1:]]
    lim = max(.02, np.ceil(np.abs(delta).max()*100/2)*.02)
    X = lambda s: 94+3.95*s
    Y = lambda d: 200-115*d/lim
    for tick in np.linspace(-lim,lim,5):
        line([(X(0),Y(tick)),(X(192),Y(tick))], '#61778b' if tick==0 else '#dce5ec', 1)
        text(80,Y(tick)+5,f'{tick:.2f}',anchor='end')
    for i, (y,name,c) in enumerate(zip(delta,['始终增强','延迟增强','自适应增强'],colors)):
        label(475+130*i,44,name,c)
        line([(X(16*j),Y(q)) for j,q in enumerate(y)],c,3)
    text(38,382,'自适应组中开启差异增强的矩阵占比',size=21)
    Y = lambda rate: 565-150*rate
    for tick in [0,.25,.5,.75,1]:
        line([(X(0),Y(tick)),(X(192),Y(tick))],'#dce5ec',1)
        text(80,Y(tick)+5,f'{100*tick:.0f}%',anchor='end')
    for i,(key,name,c) in enumerate([('attention','注意力','#058170'),('ff','前馈网络','#536db0')]):
        label(590+130*i,382,name,c)
        points = [(X(0),Y(0))]
        for r in gates:
            s = r['start']-1
            points.extend([(X(s),points[-1][1]),(X(s),Y(r[key])),(X(s+8),Y(r[key]))])
        line(points,c,3)
    for step in range(0,193,32):
        for y in [338,590]:
            text(X(step),y,str(step),anchor='middle')
    text(450,620,'已完成训练步数',anchor='middle')
    p.append('</g></svg>')
    (ROOT/'learning.svg').write_text('\n'.join(p),encoding='utf-8')


if __name__ == '__main__':
    summarize()
