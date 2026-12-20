# On the Emergence of Memory

Zehe Zhang, Jilin University. Working draft of 20 December 2026.

## Build

Compile `main.tex` in this folder with `tectonic main.tex`. The two vector figures are included. The source uses standard LaTeX packages and an inline bibliography. No separate BibTeX pass is required.

## Audit

Run `python audit.py` with NumPy for the paired-response audit. Run `python analysis.py` with NumPy, SciPy and ReportLab for the figures, intervals and algebraic checks. The figure scripts do not use the network. The manuscript prose and tables are typeset by hand. Do not treat regenerated figures as an automatic update to the text.

- `data/ordered.csv` holds five branches for each of six completed training seeds and nine scheduled evaluations.
- `data/extension.csv` follows selected seed 95101 through step 589824. Its first checkpoint duplicates the original endpoint for reference. Never pool it as an additional seed.
- `data/by_relation.csv` splits paired outcomes by visit, work and home. `p` indicates the four-statement order reversal. `n` indicates the separate name-swap construction. The number is the intervening sentence count.
- `data/recency.csv` gives percentages for rule baselines with direct access to earlier text. `data/intervals.csv` contains descriptive paired intervals across seed differences, in percentage points.
- `raw` contains the original paired predictions and frozen evaluation summaries for the included checkpoints. Natural continuation accuracies are stored as aggregates. They cannot be independently recovered from the paired predictions.
- `PROTOCOL.md` is the Chinese plan (machine paths removed) for the 12-seed study. The source bundle excludes checkpoints, unrelated experiments and credentials.

The decimal seed identifiers designate a training run and its matched evaluation stream. A paired query here consists of one person in two histories. A scenario contains two paired queries. There are 1152 paired queries per seed per delay and 192 natural continuations per seed. Interim evidence does not establish superiority of the adaptive branch. No final hypothesis tests have been declared.
