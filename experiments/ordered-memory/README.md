# Ordered stories and local activity traces

[Paper](../../papers/emergence-of-memory/) · [Protocol](PROTOCOL.md) · [Mathematical description](../../papers/emergence-of-memory/MATH.zh.md) · [Verification](../../REPRODUCE.md)

Every story is generated locally. A stream reads 512 sentences in 32 consecutive blocks of 16. The five branches receive the same text. At a within-story boundary, each adaptive branch clears its state with probability 0, .05, .20 or 1. The fifth branch uses the .05 mask and a uniform mixture. A new story resets all traces. Gradients stop at block boundaries.

| File | Role |
|---|---|
| [ordered.py](ordered.py) | Generate and segment parallel stories |
| [model.py](model.py) | Mix scales, process chunks and compute local modulation |
| [train.py](train.py) | Run a matched seed, update the slow variables and resume snapshots |
| [assess.py](assess.py) | Score natural continuation and paired interventions |
| [check_math.py](check_math.py) | Compare parallel and sequential execution and gradients on CPU |

The [historical extension script](continuation/extend.py) records how seed 95101 was continued. It requires the original optimizer state, directory layout, manifests and specific device assignment. It is retained for inspection only. The [extension outputs](../../papers/emergence-of-memory/manuscript/raw/extension/) can be audited without them.
