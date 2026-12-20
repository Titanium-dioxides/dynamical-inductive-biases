# On the Emergence of Memory

**Zehe Zhang · Jilin University**  
Working paper · 20 December 2026 · interim six-seed analysis

[Read the PDF](On-the-Emergence-of-Memory.pdf) · [中文工作稿](DRAFT.zh.md) · [数学说明](MATH.zh.md) · [LaTeX](manuscript/main.tex) · [Figures and data](manuscript/) · [Training code](../../experiments/ordered-memory/)

How far can local neural persistence take a model that cannot look back at earlier words? The paper separates three measurements. Layers can prefer a longer decay scale, predictions can depend on the past, and answers can retain the correct association after interference. Each requires a distinct test.

- [Main results](manuscript/data/ordered.csv) contain five branches, nine checkpoints and six paired seeds.
- [Selected continuation](manuscript/data/extension.csv) repeats the original endpoint as its first observation.
- [Paired intervals](manuscript/data/intervals.csv) summarize uncertainty across training seeds.
- [Archived outputs](manuscript/raw/) contain the frozen paired predictions and aggregate continuation statistics. See [audit instructions](../../REPRODUCE.md).

This draft describes a fixed data snapshot. Later training should be reported separately until all planned seeds and metrics are reconciled.
