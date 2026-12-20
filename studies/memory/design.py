"""Generate a prospective training manifest and cost model. No training or submission."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = 131072
EVENTS = 4 * 96
TARGETS = 4
SIZES = {"S": (3, 128), "M": (6, 256), "L": (8, 512)}
# Independent seed ranges across phases. The cap control uses the same L seeds.
BLOCKS = [
    ("pilot", "M", range(94001, 94003), "A E S R P Z", 24576, False),
    ("pilot", "L", range(94001, 94003), "A E", 24576, False),
    ("anchor", "S", range(94101, 94109), "A E S", STEPS, False),
    ("main", "M", range(94101, 94117), "A E S R P Z", STEPS, False),
    ("replication", "L", range(94201, 94213), "A E S", STEPS, False),
    ("capacity", "L", range(94201, 94213), "A E", STEPS, True),
]

def plan():
    rows = []
    for phase, size, seeds, arms, n, cap in BLOCKS:
        layers, width = SIZES[size]
        h = width * 3
        # Four input positions, 40 word types, untied output. No biases or affine LN.
        base = 10 * layers * width**2 + (4 + 40 + 40) * width
        for seed in seeds:
            for arm in arms.split():
                name = f"{phase}-{size}-{seed}-{arm}"
                pairs = h // 2
                active = 288 if cap else pairs
                dep = name[:-1] + "A" if arm == "R" else ""
                rows.append(dict(run=name, phase=phase, size=size, seed=seed, arm=arm,
                    depends_on=dep, layers=layers, width=width, heads=width//32,
                    base_params=base, adaptive_scalars=3*layers if arm=="A" else 0,
                    state_floats=layers*3*2*active, steps=n, events=n*EVENTS,
                    targets=n*EVENTS*TARGETS, dense_flops=6*base*n*EVENTS*TARGETS))
    return rows

def write(file, rows):
    with (ROOT/file).open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    rows=plan()
    ids={r["run"] for r in rows}
    assert len(ids)==len(rows)==196
    assert all(not r["depends_on"] or r["depends_on"] in ids for r in rows)
    assert all(r["state_floats"]==13824 for r in rows if r["phase"]=="capacity")
    assert {r["seed"] for r in rows if r["phase"]=="main"}.isdisjoint(
        {r["seed"] for r in rows if r["phase"]=="replication"})
    write("runs.csv",rows)
    budget=[]
    for phase,size,*_ in BLOCKS:
        group=[r for r in rows if r["phase"]==phase and r["size"]==size]
        total=sum(r["dense_flops"] for r in group)
        budget.append(dict(phase=phase,size=size,runs=len(group),
            base_params=group[0]["base_params"],state_floats=group[0]["state_floats"],
            events_per_run=group[0]["events"],targets_all=sum(r["targets"] for r in group),
            dense_PF=round(total/1e15,3),
            **{f"gpu_h_at_{rate}TF":round(total/1e12/rate/3600,2) for rate in (5,15,30)}))
    write("budget.csv",budget)
    print(len(rows),"planned runs, including pilots")
    print("formal targets",sum(r["targets"] for r in rows if r["phase"]!="pilot"))
    print("total GPU h, hypothetical throughput",{t:round(sum(r[f"gpu_h_at_{t}TF"] for r in budget),2) for t in (5,15,30)})

if __name__=="__main__":
    main()
