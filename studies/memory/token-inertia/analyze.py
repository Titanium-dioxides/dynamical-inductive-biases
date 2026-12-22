"""Recompute development-set summaries and plots from the released aggregate data."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (97301, 97302)
TEAL, BLUE, ORANGE, GRAY = "#00786D", "#355EB2", "#C05419", "#626E80"

def load(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def step(row):
    return -1 if row["stage"] == "before" else int(row["offset"])

def mean(rows, key):
    assert sorted(int(r["seed"]) for r in rows) == list(SEEDS)
    return np.mean([float(r[key]) for r in rows])

behavior = load("behavior")
org = load("organization")
docs = load("document_deltas")
runs = load("checkpoints")
assert len(runs) == 13 and sum(int(r["rows"]) for r in runs) == 206
for run in runs:
    end = int(run["offset"])
    final = [r for r in behavior if r["lane"] == run["lane"] and step(r) == end and r["group"] == "all"]
    assert len(final) == int(run["rows"])
    assert all(r["step"] == run["cumulative"] for r in final)
    for arm in dict.fromkeys(r["arm"] for r in final):
        rows = [r for r in final if r["arm"] == arm]
        print(run["lane"], end, arm, "accuracy %.3f%%" % (100*mean(rows, "accuracy")),
              "NLL %.5f" % mean(rows, "nll"), "reset penalty %.5f" % mean(rows, "history"))

def accuracy(arm, t):
    subset = [r for r in behavior if r["lane"] == "main/GINC" and step(r) == t and r["arm"] == arm]
    return mean(subset, "accuracy")*100

def effect(arm, label, t=8192):
    subset = [r for r in org if r["intervention"] == label and r["arm"] == arm and step(r) == t]
    return mean(subset, "delta_nll_first")

# GINC probes use four queries per document. Pair seeds on each document, then
# resample whole documents. These intervals condition on the two trained seeds.
def by_document(rows, arm, field):
    rows = [r for r in rows if r["arm"] == arm]
    return np.array([mean([r for r in rows if int(r["document"]) == d], field) for d in range(50)])

weights = np.random.default_rng(713).multinomial(50, [1/50]*50, 5000)/50
def interval(v):
    return np.quantile(weights @ v, [.025,.975])

for arm in ["M1","M6","Off"]:
    for key in list(docs[0])[3:]:
        v = by_document(docs, arm, key)
        if key.startswith("FFN"):
            np.testing.assert_allclose(v.mean(), effect(arm,key), atol=1e-5)
        if arm == "Off":
            assert np.max(abs(v)) < 2e-5
        print(arm, key, "%.6f [%.6f, %.6f]" % (v.mean(), *interval(v)))

plt.rcParams.update({"font.size":10, "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#BDC8D3","axes.labelcolor":"#344355",
                     "xtick.color":"#344355","ytick.color":"#344355",
                     "axes.titleweight":"bold","axes.titlecolor":"#172F4A",
                     "legend.frameon":False, "legend.fontsize":9})
def base(ax, title, ylabel):
    ax.grid(axis="y",color="#E0E7ED",linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left",pad=14)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0,pad=6)

def finish(fig, name):
    fig.savefig(ROOT / (name+".png"),dpi=185,facecolor="white",bbox_inches="tight",pad_inches=.2)
    plt.close(fig)

fig, (a,b) = plt.subplots(1,2,figsize=(11.5,4.2),layout="constrained")
fig.get_layout_engine().set(wspace=.08)
base(a,"A   GINC  /  First-token prediction","Accuracy (%)")
ts = [-1,0,256,1024,4096,8192]
a.axvline(.5, color="#9DABBA",ls=":",lw=1.2)
for arm,c,m in [("M1",TEAL,"o"),("M6",BLUE,"s"),("Uniform",ORANGE,"^"),("Off",GRAY,"D")]:
    a.plot(range(6),[accuracy(arm,t) for t in ts],color=c,label=arm,marker=m,ms=5,lw=2)
a.set(xticks=range(6),xticklabels=["Old","0","256","1,024","4,096","8,192"],ylim=(0,53))
a.set_xlabel("Checkpoint  /  additional updates")
a.legend(ncol=2,loc="upper left")
base(b,"B   M1  /  Layer-specific history swaps","First-token NLL increase (nats)")
xx=np.arange(1,7)
for shift,band,c in [(-.25,"fast",TEAL),(0,"mid",BLUE),(.25,"slow",ORANGE)]:
    yy=[effect("M1",f"FFN_{band}_L{i}") for i in xx]
    b.bar(xx+shift,yy,.24,color=c,label=band.capitalize())
    for seed in SEEDS:
        vals=[float(next(r["delta_nll_first"] for r in org if step(r)==8192 and r["arm"]=="M1"
                         and int(r["seed"])==seed and r["intervention"]==f"FFN_{band}_L{i}")) for i in xx]
        b.scatter(xx+shift,vals,s=12,facecolors="white",edgecolors=c,lw=.9,zorder=4)
b.axhline(0,color="#B5C2CF",lw=.7)
b.set(xticks=xx,ylim=(-.06,1.73),xlabel="Transformer layer at +8,192 updates")
b.legend(ncol=3,loc="upper left")
finish(fig,"ginc-layers")

lag = load("lag")
gaps = [1,2,4,8,16,32]
fig,axes = plt.subplots(1,2,figsize=(11.5,3.8),layout="constrained")
fig.get_layout_engine().set(wspace=.08)
for ax,field,title in zip(axes,["other_doc","suffix_only"],
                          ["A   Replace prefix with another document","B   Remove prefix"]):
    base(ax,title,"First-token NLL increase (nats)")
    for arm,color,marker in [("M1",TEAL,"o"),("M6",BLUE,"s")]:
        ys, bounds = [], []
        for gap in gaps:
            subset = [r for r in lag if int(r["gap"]) == gap]
            v = by_document(subset, arm, field)
            if gap == 16:
                np.testing.assert_allclose(v,by_document(docs,arm,field),atol=2e-5)
            ys.append(v.mean())
            bounds.append(interval(v))
            print(arm,field,gap,"%.6f [%.6f, %.6f]" % (ys[-1], *bounds[-1]))
        lo,hi = np.array(bounds).T
        ax.fill_between(range(6),lo,hi,alpha=.13,color=color)
        ax.plot(range(6),ys,color=color,label=arm,marker=marker,lw=2,ms=5)
    ax.set(xticks=range(6),xticklabels=gaps,xlabel="Identical recent records retained")
    ax.axhline(0,color=GRAY,lw=.7,ls=":")
    ax.legend(loc="upper right")
finish(fig,"prefix-effects")
