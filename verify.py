"""Offline release checks. Run with Python 3.10+ and NumPy."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "papers/emergence-of-memory/manuscript"
ARMS = ("carry", "drop05", "drop20", "reset", "fixed05")
MANIFESTS = {
    "ordered-memory": "3d52147c007e9d979dc930079b518d4bfcf69998b276326f66c42edf6b53cbb6",
    "controlled-rotation": "82167d7306e40bee85c5434ba464fc8f4ec0e87e3f1313e2dd898431b2ed858b",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path):
    return {name: h for h, name in (s.split() for s in path.read_text().splitlines())}


def sources():
    for study, expected in MANIFESTS.items():
        folder = ROOT / "experiments" / study
        old = folder / "original.sha256.txt"
        assert digest(old) == expected, old
        before = manifest(old)
        public = manifest(folder / "locked.sha256")
        assert public.keys() == before.keys()
        assert {k for k in before if before[k] != public[k]} == {"PROTOCOL.md"}
        for name, value in public.items():
            assert digest(folder / name) == value, name
        print(study, len(public) - 1, "original Python files verified", flush=True)


def table(path):
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {(int(r["seed"]), int(r["step"]), r["arm"]): r for r in rows}
    assert len(keyed) == len(rows), path
    return keyed


def rotations():
    folder = ROOT / "experiments/controlled-rotation/retrieved"
    rows = table(folder / "rotary.csv")
    scores = ("count8", "count32", "sum8", "sum32", "lookup0", "lookup")
    arms = ("ema", "fixed", "accumulate", "relative", "cosine", "both")
    steps = (0, 4096, 16384, 32768, 65536, 98304, 131072)
    assert rows.keys() == {(s, t, a) for s in range(96101, 96106)
                           for t in (steps if s < 96105 else steps[:3]) for a in arms}
    seen = set()
    for path in (folder / "runs").glob("*/eval_*.json"):
        info = json.loads(path.read_text(encoding="utf8"))
        assert int(path.parent.name) == info["seed"] and tuple(info["arms"]) == arms
        for i, arm in enumerate(arms):
            key = info["seed"], int(path.stem.split("_")[1]), arm
            seen.add(key)
            for col in scores:
                assert math.isclose(float(rows[key][col]), info["metrics"][col][i],
                                    abs_tol=1e-6), (key, col)
    assert seen == rows.keys()
    print(len(rows), "rotation rows verified", flush=True)


def memory():
    subprocess.run([sys.executable, str(PAPER / "audit.py")], check=True)
    rows = table(PAPER / "data/ordered.csv")
    ext = table(PAPER / "data/extension.csv")
    steps = (0, 16384, 32768, 65536, 131072, 196608, 262144, 327680, 393216)
    seeds = range(95101, 95107)
    assert rows.keys() == {(s, t, a) for s in seeds for t in steps for a in ARMS}
    assert {s for s, _, _ in ext} == {95101} and max(t for _, t, _ in ext) == 589824
    print("arm           slow    retained    cleared    p32 both correct")
    for arm in ARMS:
        endpoint = [rows[s, steps[-1], arm] for s in seeds]
        repeated = ext[95101, steps[-1], arm]
        for k in ("slow", "carry_place", "clear_place", "p32"):
            assert math.isclose(float(endpoint[0][k]), float(repeated[k]), abs_tol=1e-5)
        slow, keep, clear = [mean(float(r[c]) for r in endpoint)
                             for c in ("slow", "carry_place", "clear_place")]
        both = sum(int(r["p32_dual_n"]) for r in endpoint)
        print(f"{arm:10} {slow:7.2%} {keep:9.2f}% {clear:9.2f}%   {both}/{len(seeds)*1152}")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O so assertions are active.")
    sources()
    rotations()
    memory()
