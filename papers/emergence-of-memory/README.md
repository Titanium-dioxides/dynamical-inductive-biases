# Activity-Dependent Inertia: A Dynamical Inductive Bias for the Emergence of Memory

**Zehe Zhang · Jilin University**

**[Preprint v1.1](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.1)** · [Read the paper](preprint-v1.1/ADI-v1.1-en.pdf) · [LaTeX](preprint-v1.1/ADI-v1.1-en-source.zip) · [Version notes](preprint-v1.1/) · [BibTeX](preprint-v1.1/citation.bib)

The architecture provides persistence. Learning gives it a function. After extended training, three of twelve ADI runs learned selective two-key retrieval. Matched clock comparisons and visual interventions trace how earlier activity shapes later decisions.

[Previous release v1.0](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.0) · [中文全文 v1.0](preprint-v1.0/ADI-v1.0-zh.pdf) · [v1.0 data and verification](preprint-v1.0/)

## Earlier working paper · 20 December 2026 · interim six-seed analysis

[Read the PDF](On-the-Emergence-of-Memory.pdf) · [中文工作稿](DRAFT.zh.md) · [数学说明](MATH.zh.md) · [LaTeX](manuscript/main.tex) · [Figures and data](manuscript/) · [Training code](../../experiments/ordered-memory/)

How far can local neural persistence take a model that cannot look back at earlier words? The paper separates three measurements. Layers can prefer a longer decay scale, predictions can depend on the past, and answers can retain the correct association after interference. Each requires a distinct test.

- [Main results](manuscript/data/ordered.csv) contain five branches, nine checkpoints and six paired seeds.
- [Selected continuation](manuscript/data/extension.csv) repeats the original endpoint as its first observation.
- [Paired intervals](manuscript/data/intervals.csv) summarize uncertainty across training seeds.
- [Archived outputs](manuscript/raw/) contain the frozen paired predictions and aggregate continuation statistics. See [audit instructions](../../REPRODUCE.md).

This draft describes a fixed data snapshot. Later training should be reported separately until all planned seeds and metrics are reconciled.
