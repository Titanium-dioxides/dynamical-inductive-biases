# Sparse rotation controlled by upper layers

[Protocol](PROTOCOL.md) · [Phase and feedback rules](phase.py) · [Model](model.py) · [Interim report](retrieved/INTERIM.md) · [Measurements](retrieved/rotary.csv)

This experiment tests whether a Transformer trained from scratch on story prediction can use sparse rotations for counting, arithmetic modulo four and associative lookup. The training stream contains no explicit math or lookup instruction. The six matched variants include ordinary persistence, fixed rotation, accumulated and relative rotation, cosine gating and joint rotation.

The archived snapshot includes 96101–96104 at all seven checkpoints through 131,072 steps. Seed 96105 contributes only steps 0, 4,096 and 16,384. Eight seeds were planned. The [report](retrieved/INTERIM.md) gives a separate sample size at each step. Comparisons across different checkpoints therefore need care.

Run `python report.py` in this directory to regenerate the report from the archived JSON summaries. Per-trial rotation arrays and training checkpoints are excluded. The full CSV also contains supplemental diagnostics. The [verification script](../../verify.py) checks the direct task scores against the summaries. Read the [earlier targeted experiments](../../studies/operators/actions/RESULTS.md) separately.
