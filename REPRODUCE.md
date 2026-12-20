# Reproducing the snapshot

## 1. Audit the published numbers on CPU

Start in the repository root. Use Python 3.10 or newer in a separate environment. The only dependency for this step is NumPy.

```sh
python -m pip install numpy
python verify.py
```

The script checks the two public source manifests against their historical hashes, checks seed and checkpoint coverage, and compares six direct rotation metrics to archived summaries. It runs the [paper audit](papers/emergence-of-memory/manuscript/audit.py) on 270 main rows and 20 continuation rows. The audit reconstructs paired decisions from saved predictions. Natural next-location accuracy is available only in aggregate. Then it prints the five conditions at step 393,216. Run without Python optimization so that assertions remain enabled.

## 2. Check the equations

With a recent PyTorch installation and NumPy, run the following from the root.

```sh
cd experiments/ordered-memory
python check_math.py
```

This is a CPU FP32 consistency test using random inputs, two streams, a retained and a cleared state, and all five branches. It compares logits, terminal states and gradients to sequential computation. It does not estimate task accuracy.

## 3. Rebuild the paper

From the root with NumPy, SciPy, ReportLab and Tectonic installed, run the commands below in a scratch clone. Figure generation overwrites the supplied vector plots.

```sh
cd papers/emergence-of-memory/manuscript
python analysis.py
tectonic main.tex
```

The [source notes](papers/emergence-of-memory/manuscript/README.md) list the tables and raw output fields. The paper text and tables require manual review if the sample changes. The separately supplied PNG can be rendered with Matplotlib by running `python figure.py` in the parent directory.

## 4. Train a new matched seed

These are long GPU experiments. Use Linux, CUDA-enabled PyTorch with fused AdamW support, NumPy, SciPy, and GNU sha256sum. Run each command in its stated directory on a single visible GPU with space for checkpoints. Each command starts all branches for that seed, and can resume an existing local run.

| Directory | Command | Updates per seed |
|---|---|---:|
| [Ordered memory](experiments/ordered-memory/) | `python train.py 95101` | 393,216 |
| [Controlled rotation](experiments/controlled-rotation/) | `python train.py 96101` | 131,072 |

Both datasets are procedurally generated. New outputs go to the local `runs/` directory. The paper audit always reads the fixed snapshot. The rotation report prefers the supplied `retrieved/` directory when present. Use a separate training copy without that directory to analyze new rotation runs. Final summaries require all planned seeds. Identical numerical training trajectories across software or hardware versions are not guaranteed.

## Provenance

Each experiment includes `original.sha256.txt`, the historical manifest, and `locked.sha256`, the public manifest used by training. Only the protocol document hash changed after replacing machine-specific directories with portable paths. Python files listed in each original manifest remain byte-identical. The manifest digest is part of checkpoint identity, so old private checkpoints and public reruns have distinct signatures. Model weights, optimizer states and server logs are excluded.

[Historical studies](studies/) have different dependencies and coverage. These steps apply to the two experiment folders only.
