"""Regenerate both figures using NumPy and Matplotlib, with no network access."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from verify import ROOT, SEEDS, ARMS, rows, select, one

INK = "#192C42"
GRAY = "#66778B"
TEAL = "#007D79"
BLUE = "#25559A"
RUST = "#BC511D"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": "#BCC7D1", "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.axisbelow": True, "grid.color": "#DAE2E9", "grid.linewidth": .65,
                     "font.family": "DejaVu Sans", "figure.facecolor": "white"})


def trajectory():
    data = select(rows("j1_trajectory.csv"), panel="11", split="dev")
    fig, axs = plt.subplots(2, 3, figsize=(10.8, 5.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=.082, right=.98, bottom=.139, top=.807, hspace=.18, wspace=.12)
    fig.text(.045, .936, "J1    |    Full context, high rule reuse and frequent switching",
             weight="bold", fontsize=13)
    fig.text(.045, .885, "All four late answers correct on the development set (%)", fontsize=10)
    handles = []
    for i, depth in enumerate((2,4)):
        k = f"D{depth}_all4"
        upper = max(float(r[k]) for r in data)*100
        for j, seed in enumerate(SEEDS):
            ax = axs[i,j]
            for a, c, m in zip(ARMS, (GRAY, RUST, BLUE), ("o","s","^")):
                t = sorted(select(data, seed=seed, arm=a), key=lambda r:int(r["step"]))
                x = [int(r["step"])/1024 for r in t]
                y = [float(r[k])*100 for r in t]
                line, = ax.plot(x,y,color=c,lw=1.65,marker=m,ms=4.6,markeredgecolor="white",
                                markeredgewidth=.55,label=a)
                if i == j == 0:
                    handles.append(line)
            ax.set_xlim(-2,66)
            ax.set_xticks([0,16,32,48,64])
            ax.set_ylim(0,upper*1.12)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y")
            ax.tick_params(length=2)
            if i==0:
                ax.set_title("Seed  "+seed, fontsize=10.5, fontweight="bold", pad=8)
            if j==0:
                ax.set_ylabel(f"Layer {depth}   (%)", labelpad=6)
    fig.legend(handles=handles, ncol=3,frameon=False,loc="upper right",
               bbox_to_anchor=(.985,.948),columnspacing=1.2,handlelength=1.8)
    fig.text(.53,.047,"Training updates  (× 1,024)",ha="center")
    fig.savefig(ROOT/"j1.png", dpi=180)
    plt.close(fig)


def contrasts():
    table = select(rows("components.csv"), task="GINC", split="confirm", age=327680,
                   arm="U2", mode="matched", suffix=1)
    fig, axes = plt.subplots(1,3,figsize=(10.8,3.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.97,bottom=.215,top=.68,wspace=.15)
    fig.text(.04,.915,"GINC    |    Direction and magnitude at the second feed-forward layer",
             weight="bold",fontsize=13)
    fig.text(.04,.832,"Matched residual perturbations, 327,680 updates. Bars show 95% document bootstrap intervals.",
             fontsize=10)
    for ax,(way, donor, title) in zip(axes,[
            ("restore","other","Restore  /  other document"),
            ("damage","other","Damage  /  other document"),
            ("restore","earlier","Restore  /  same document")]):
        ax.set_title(title,fontsize=10,weight="bold",pad=9)
        ax.axvline(0,color=GRAY,lw=.9)
        ax.set_yticks(range(4),["97301","97302","97303","97304"])
        ax.set_ylim(3.54,-.55)
        ax.set_xlim(-.105,.425)
        ax.set_xticks([-.1,0,.1,.2,.3,.4])
        ax.tick_params(length=2,labelsize=9)
        ax.grid(axis="x")
        for i in range(4):
            for eff, c, m, dy in [("norm_adv_prefix",TEAL,"o",-.14),("dir_adv_suffix",RUST,"s",.14)]:
                t = one(table,way=way,donor=donor,seed=97301+i,effect=eff)
                v,lo,hi = (float(t[s]) for s in ("mean","low","high"))
                assert -.105 < lo <= v <= hi < .425
                ax.errorbar(v,i+dy,xerr=[[v-lo],[hi-v]],fmt=m,color=c,ms=5,lw=1.4,capsize=2)
    axes[0].set_ylabel("Seed")
    fig.legend(handles=[
        Line2D([],[], color=TEAL,marker="o", label="Prefix (127 records)    magnitude − direction"),
        Line2D([],[], color=RUST,marker="s", label="Last record    direction − magnitude")],
        loc="lower center", frameon=False, ncol=2, fontsize=9.5,bbox_to_anchor=(.5,.008))
    fig.text(.53,.102,"Difference in loss effects  (nat)", ha="center",fontsize=9.5)
    fig.savefig(ROOT/"ginc.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    trajectory()
    contrasts()
