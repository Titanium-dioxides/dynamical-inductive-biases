"""Audit the released aggregate data. Python 3.10+ and NumPy. No GPU required."""

from pathlib import Path
from statistics import mean
import csv
import gzip
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = ("Off", "S", "U2")
SEEDS = ("98511", "98512", "98513")
STEPS = (0, 1024, 4096, 8192, 16384, 32768, 49152, 65536)
TASKS = ("Bind", "Delay", "Update", "Recognize", "StateBench", "Boxes")


def rows(filename):
    path = ROOT / "data" / filename
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def select(table, **query):
    return [r for r in table if all(r[k] == str(v) for k, v in query.items())]


def one(table, **query):
    hits = select(table, **query)
    if len(hits) != 1:
        raise ValueError((query, len(hits)))
    return hits[0]


def matched_ci(diff):
    """Match the scorer's paired resampling of 4096 equally weighted families."""
    rng = np.random.default_rng(946128)
    samples = np.concatenate([
        diff[rng.integers(0, len(diff), (100, len(diff)))].mean(1)
        for _ in range(20)
    ])
    return [diff.mean(), *np.quantile(samples, [.025, .975])]


def pct(x):
    return f"{100 * float(x):.2f}"


def verify_j1():
    scores = rows("j1_trajectory.csv")
    events = rows("j1_events.csv")
    intervals = rows("j1_intervals.csv")
    families = rows("j1_families.csv.gz")
    pairs = rows("j1_pairs.csv.gz")
    probes = rows("j1_interventions.csv")
    gate = rows("j1_depth_screen.csv")
    assert sorted(r["seed"] for r in gate) == list(SEEDS)
    assert len(scores) == len(SEEDS) * 3 * (len(STEPS) * 4 + 6)
    test = select(scores, split="test", step=65536)
    early, late = [], []
    for seed in SEEDS:
        fam = select(families, seed=seed)
        assert sorted(int(r["family"]) for r in fam) == list(range(4096))
        print("\nJ1", seed, "D2, D4, final query at D4 (%)")
        for arm in ARMS:
            t = one(test, panel="11", arm=arm, seed=seed)
            e = one(events, arm=arm, seed=seed, layer="D4")
            assert t["D4_last"] == e["event8"]
            print(arm, *(pct(t[k]) for k in ("D2_all4", "D4_all4", "D4_last")))
        for level in ("D2", "D4"):
            def rate(arm):
                counts = np.array([int(r[f"{arm}_{level}"]) for r in fam])
                assert np.all((counts >= 0) & (counts <= 16))
                assert counts.mean()/16 == float(one(test, seed=seed, panel="11", arm=arm)[level+"_all4"])
                return counts/16
            for ref in ("Off", "S"):
                d = rate("U2") - rate(ref)
                ci = matched_ci(d)
                r = one(intervals, panel="11", seed=seed, layer=level, reference=ref)
                np.testing.assert_allclose(ci, [float(r[k]) for k in ("delta", "low", "high")], atol=1e-12)
                print(level, "U2 minus", ref, "pp [low high]", *map(pct, ci))

        def d2(arm, step):
            return float(one(scores, seed=seed, split="dev", step=step, panel="11", arm=arm)["D2_all4"])
        def first(arm):
            return next((b for a, b in zip(STEPS, STEPS[1:])
                         if min(d2(arm,a), d2(arm,b)) >= .90), np.inf)
        late.append(all(d2("U2", t) > max(d2("Off", t), d2("S", t)) for t in STEPS[-2:]))
        early.append(first("U2") < min(first("Off"), first("S")))
        record = one(gate, seed=seed)
        assert [str(late[-1]), str(early[-1])] == [record["late_superiority"], record["earlier"]]
        print("D2 late win / earlier 90%:", late[-1], early[-1])

        for case, n in (("init", 4096), ("rule", 3095), ("event", 3295)):
            sub = select(pairs, seed=seed, case=case)
            assert len({r["family"] for r in sub}) == len(sub) == n
            for arm in ("S", "U2"):
                p = one(probes, seed=seed, split="test", step=65536, arm=arm, layer="D4", case=case)
                assert n == int(p["changed"])
                def ok(field):
                    return np.array([int(x[f"{arm}_{field}"]) for x in sub])
                hits = [ok("base") & ok(m) for m in ("ADI", "KV", "both")]
                for success, mode in zip(hits, ("ADI", "KV", "both")):
                    assert success.mean() == float(p["paired_" + mode])
                extra = matched_ci(hits[2] - hits[1])
                assert abs(extra[0] - float(p["extra"])) < 1e-12
                if (seed, arm, case) == ("98512", "U2", "rule"):
                    assert (hits[1] & hits[2]).sum() == hits[1].sum() == 462
                    assert hits[2].sum() == 465
                print(case, arm, n, "ADI/KV/both", *(int(x.sum()) for x in hits),
                      "both minus KV, pp [low high]", *map(pct, extra))
    print("\nIndependent depth study screen:", sum(late) >= 2 or sum(early) >= 2)
    for panel in ("11", "10", "01", "00", "names", "wording"):
        print(panel, "D2, D4, D4 last (seed means, %)")
        for arm in ARMS:
            t = select(test, arm=arm, panel=panel)
            assert len(t) == len(SEEDS)
            print(arm, *(pct(mean(float(r[k]) for r in t)) for k in ("D2_all4", "D4_all4", "D4_last")))


def verify_memory():
    data = rows("memory.csv")
    diffs = rows("memory_differences.csv")
    for task in TASKS:
        group = "nonempty" if task == "Boxes" else "all"
        table = select(data, task=task, group=group)
        step = max(int(r["step"]) for r in table)
        t = select(table, step=step)
        assert len({(r["arm"],r["seed"]) for r in t}) == len(t) == 20
        print("\n", task, step, "hit/paired, n =", t[0]["queries"], t[0]["pairs"])
        for arm in dict.fromkeys(r["arm"] for r in t):
            h = select(t, arm=arm)
            assert sorted(r["seed"] for r in h) == ["97301","97302"]
            print(arm, "/".join(pct(mean(float(r[k]) for r in h)) for k in ("hit","paired")), end="  ")
        print()
        checks = select(diffs, task=task, group=group, step=step)
        assert checks
        for d in checks:
            delta = []
            for seed in ("97301","97302"):
                a = one(t, seed=seed, arm=d["arm"])
                m, ref = d["metric"], d["reference"]
                value = a[ref] if ref in ("clear","bag_guess") else one(t, seed=seed, arm=ref)[m]
                delta.append(float(a[m])-float(value))
            np.testing.assert_allclose([*delta, mean(delta)],
                [float(d[k]) for k in ("seed1","seed2","delta")], atol=1e-12)
    for r in select(data, task="Delay", arm="H8", step=16384):
        if r["group"] in ("all","gap9-14","misleading_same_key"):
            print(r["seed"], r["group"], "n", r["pairs"], "hit/clear/paired",
                  *(pct(r[k]) for k in ("hit","clear","paired")))


def verify_components():
    scores = rows("formation.csv")
    data = rows("components.csv")
    for task, split in (("GINC", "test"), ("H1", "dev")):
        t = select(scores, task=task, split=split)
        last = max(int(r["step"]) for r in t if len(select(t,step=r["step"])) == 4)
        for a in ("U2","H8"):
            sub = select(t, step=last, arm=a)
            assert len(sub)==2
            print(task, split, last, a, pct(mean(float(r["accuracy"]) for r in sub)))
    u = select(data, task="GINC", age=327680, split="confirm", mode="matched")
    for seed in ("97301","97302","97303","97304"):
        for way, donor in (("restore","other"), ("damage","other"), ("restore","earlier")):
            q = select(u, seed=seed, donor=donor, way=way)
            v = {r["effect"]: float(r["mean"]) for r in q}
            r = one(q,effect="interaction")
            a = v["prefix_norm"] - v["prefix_dir"]
            b = v["suffix_dir"] - v["suffix_norm"]
            np.testing.assert_allclose([a,b,a+b],
                [v[k] for k in ("norm_adv_prefix","dir_adv_suffix","interaction")], atol=1e-12)
            print(seed, way, donor, *(f"{x:.3f}" for x in (a,b,a+b,float(r["low"]),float(r["high"]))))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Please run without -O so assertions remain active.")
    verify_j1()
    verify_memory()
    verify_components()
    print("\nAll checks passed.")
