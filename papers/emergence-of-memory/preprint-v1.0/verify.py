"""Check the reported v1.0 comparisons from the bundled decisions. Requires NumPy."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent / "data"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def interval(x, families):
    """Percentile interval resampling represented families, conditional on fits."""
    ids = np.unique(families, return_inverse=True)[1]
    sums = np.bincount(ids, weights=x)
    counts = np.bincount(ids)
    rng = np.random.default_rng(122417)
    draws = []
    for _ in range(20):
        ix = rng.integers(len(sums), size=(100, len(sums)))
        draws.extend(sums[ix].sum(1) / counts[ix].sum(1))
    return np.percentile(draws, [2.5, 97.5])


def check_context(a):
    for row in read("order"):
        for k in ("rule", "first", "both", "targetReminder", "targetQ", "meanBoth", "meanLock"):
            if row[k]:
                tag = "order_{arm}_{seed}_{order}_".format(**row) + k
                assert a[tag].size == (19704 if k in ("first", "both") else 21248)
                assert a[tag].sum() == float(row[k])
    for row in read("routes"):
        def hits(seed, k):
            return a[f"order_S_{seed}_{row['order']}_{k}"]
        shared = hits(98511, "rule") & hits(98512, "rule")
        diff = (shared & hits(98511, "targetReminder") & ~hits(98512, "targetReminder")
                & ~hits(98511, "targetQ") & hits(98512, "targetQ"))
        mask = shared if row["subset"] == "shared" else np.ones_like(shared)
        assert (diff.sum(), mask.sum()) == (int(row["hits"]), int(row["n"]))
        np.testing.assert_allclose(interval(diff[mask], a["family"][mask]),
                                   [float(row["lo"]), float(row["hi"])], atol=1e-8)
        print(row["order"], row["subset"], int(diff.sum()), "/", int(mask.sum()))
    assert len(read("reminders")) == 72
    for row in read("reminders"):
        tag = "extra_{arm}_{seed}_{condition}_".format(**row)
        for field, key in [("rule", "rule"), ("chain", "both")]:
            assert a[tag + field].sum() == int(row[key])
            assert a[tag + field].size == int(row[key + "_n"])
    for seed in (98511, 98512, 98513):
        net = a[f"net_{seed}"]
        assert len(net) == 4096
        print("Intermediate-result net transfer (pp)", seed, round(net.mean()*100, 3))


def check_delay(a):
    delay = read("delay_checked")
    assert len(delay) == 28
    for sched, expected in [("固定", 6), ("随机", 14)]:
        panel = [r for r in delay if r["schedule"] == sched]
        assert len(panel) == 14 and sum(int(r["native_grid_correct"]) >= 1710 for r in panel) == expected
    clock = [float(r["first_cost"]) for r in read("clock_checked")
             if r["clock"] == "标量 ADI" and r["replay"] == "shift1"]
    assert len(clock) == 3 and round(np.mean(clock), 3) == 1.267
    rows = read("longitudinal")
    assert len(rows) == 96
    for r in rows:
        prefix = "trace_{schedule}_{arm}_{seed}_{step}_".format(**r)
        for k in ("base", "ffn", "query", "filler", "direction", "norm"):
            field = "baseline" if k == "base" else k
            if r[field]:
                assert a[prefix+k].size == 108 and a[prefix+k].sum() == float(r[field])
        assert np.array_equal(a[prefix+"ffn"], a[prefix+"base"])
        assert not (a[prefix+"filler"] | a[prefix+"query"]).any()
    for schedule, expected in [("A", [2, 2, 2, 2]), ("B", [7, 9, 11, 12])]:
        perf = [sum(int(r["ffn"]) == 108 for r in rows if int(r["step"]) == step and r["schedule"] == schedule)
                for step in (24576, 32768, 49152, 65536)]
        assert perf == expected
        print("Runs with 108 reversals", schedule, perf)


def check_binding(a):
    rows = read("binding")
    assert len(rows) == 56
    for r in rows:
        start = 0 if r["test"] == "double" else 8
        pred = a["keys_{train}_{arm}_{seed}".format(**r)][start:start+8]
        gold = a["gold"][start:start+8]
        assert np.all(gold[::2] != gold[1::2])
        ok = (pred == gold).reshape(2, 2, 2, 512)
        same = (pred[::2] == pred[1::2]).mean()
        np.testing.assert_allclose([ok.mean(), ok.all((1,2)).mean(), ok.all((0,1,2)).mean(), same],
                                   [float(r[k]) for k in ("correct", "four", "eight", "same_answer")])
    adi = [r for r in rows if r["arm"] != "Mamba"]
    double = [r for r in adi if r["train"] == "B" and r["test"] == "double"]
    assert len(double) == 12 and all(float(r["four"]) == 0 for r in double)
    assert sum(float(r["eight"]) == 1 for r in adi if r["train"] == "A" and r["test"] == "single") == 11
    print("Lowest invariant-answer rate (%)", round(min(float(r["same_answer"]) for r in double)*100, 2))


def check_video(a):
    rows = read("vision")
    assert len(rows) == 27
    for row in rows:
        for k in ("A", "B", "C", "D", "restore", "test", "reversal", "clamp9"):
            if row[k]:
                v = a["vision_{model}_{seed}_".format(**row) + k]
                assert len(v) == 4096 and v.sum() == float(row[k])
    for model in ("S2","U22","S3","U23","S4","U24"):
        counts = np.array([[int(r[k]) for k in "ABCD"] for r in rows if r["model"] == model])
        acc = counts.mean(0) / 4096 * 100
        print(model, "accuracy (%) and drops (pp)", np.round(np.r_[acc[0], acc[0] - acc[1:]], 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    with np.load(ROOT / "decisions.npz", allow_pickle=False) as arrays:
        check_context(arrays)
        check_delay(arrays)
        check_binding(arrays)
        check_video(arrays)
    print("Checks passed.")
