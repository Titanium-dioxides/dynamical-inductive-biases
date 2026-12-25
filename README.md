# Dynamical Inductive Biases for Self-Organization in Neural Networks

**Zehe Zhang · Jilin University**  
[中文介绍](README.zh.md) · [Preprint v1.1](papers/emergence-of-memory/preprint-v1.1/ADI-v1.1-en.pdf) · [Reproduction guide](REPRODUCE.md) · [Study index](studies/README.md)

[Research memo · Activity-dependent inertia, memory, and parallel training (中文, 22 Dec 2026)](docs/memos/2026-12-22-adi.md)

**[Experiment report · Full-context reasoning and memory with ADI (中文, 23 Dec 2026)](studies/memory/adi-j1-2026-12-23/)** · [Data](studies/memory/adi-j1-2026-12-23/data/) · [Verification](studies/memory/adi-j1-2026-12-23/verify.py)

**What should one computation change about the next?** Imagine two trees with the same genes. In one patch of soil, roots that have just taken up nutrients find more nearby on their next visit. Which paths will the trees develop, and how will those paths shape what they can learn?

This series studies small changes to how neural networks reuse computation. We test gradient sharing during learning, the persistence of local activity during inference, and sparse geometric transformations for counting and addressing.

## Activity-Dependent Inertia: A Dynamical Inductive Bias for the Emergence of Memory

**[Preprint v1.1](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.1)** · [Read the paper](papers/emergence-of-memory/preprint-v1.1/ADI-v1.1-en.pdf) · [LaTeX](papers/emergence-of-memory/preprint-v1.1/ADI-v1.1-en-source.zip) · [Version notes](papers/emergence-of-memory/preprint-v1.1/) · [BibTeX](papers/emergence-of-memory/preprint-v1.1/citation.bib)

The architecture provides persistence. Learning gives it a function. After extended training, three of twelve ADI runs learned selective two-key retrieval. Matched clock comparisons and visual interventions trace how earlier activity shapes later decisions.

[Previous release v1.0](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.0) · [中文全文 v1.0](papers/emergence-of-memory/preprint-v1.0/ADI-v1.0-zh.pdf) · [v1.0 data and verification](papers/emergence-of-memory/preprint-v1.0/)

**[Token-level inertia · December 2026 interim report (中文)](studies/memory/token-inertia/)** · [Per-seed results](studies/memory/token-inertia/data/behavior.csv) · [Analysis](studies/memory/token-inertia/analyze.py)

In a separate four-task study, M1 reaches 45.90% first-token accuracy on GINC after 8,192 additional updates. Both seeds concentrate slow-channel sensitivity in layer 4. Shuffling older records while fixing the last 16 has little effect on predictions.

### Earlier study with sentence-level traces

[English draft and LaTeX](papers/emergence-of-memory/) · [中文工作稿](papers/emergence-of-memory/DRAFT.zh.md) · [数学推导](papers/emergence-of-memory/MATH.zh.md) · [Model](experiments/ordered-memory/model.py) · [Per-seed data](papers/emergence-of-memory/manuscript/data/ordered.csv)

A frozen Transformer reads a synthetic story one sentence at a time. It discards the text and attention cache after every sentence. Three exponentially decaying traces of local activity and co-activity modulate paired feed-forward channels on the next sentence. Six layers learn 18 scale-mixing logits during training. Each stream carries 13,824 floating-point values at inference.

**Interim snapshot · 6 of 12 planned seeds · 393,216 updates.** The table gives equal-weight means across matched seeds. The two accuracy columns use the same trained branch with different evaluation interventions at the batch boundary.

| Training reset probability | Mean slow weight | Next location, history retained | Next location, history cleared |
|---|---:|---:|---:|
| 0% | 83.16% | 23.52% | 7.29% |
| 5% | 71.30% | 19.88% | 6.60% |
| 20% | 61.11% | 11.98% | 6.60% |
| 100% | 8.57% | 8.68% | 6.16% |
| 5%, fixed mixture | 33.33% | 15.97% | 7.38% |

**What survived interference?** With continuous training histories, keeping traces helped next-location prediction. Yet after 32 intervening sentences, that branch answered both versions of an order-reversal query correctly **zero times in 6,912 pairs**. The evidence distinguishes access to history from reliable person–location binding. The adaptive versus fixed comparison remains inconclusive. [Paired intervals](papers/emergence-of-memory/manuscript/data/intervals.csv)

![Training curves for scale preference, prediction and binding with selected continuation shown separately](papers/emergence-of-memory/figure1.png)

The [continuation of seed 95101](papers/emergence-of-memory/manuscript/data/extension.csv) is exploratory. This snapshot ends at 589,824 updates for that seed. It contributes no additional independent seed.

## Research series

| Question | Evidence |
|---|---|
| Can a rule learned in one context be used in another? | [Rule transfer](studies/discovery/rule_probe/) · [Cross-task probes](studies/discovery/relation_probe/) |
| Can gradients organize sharing and specialization? | [Forward-equivalent updates](studies/learning/plasticity/) · [Layer roles](studies/learning/roles/RESULTS.md) · [Continual learning](studies/learning/continual/RESULTS.md) |
| Can local persistence support memory? | [Short delays](studies/memory/temporal/RESULTS.md) · [Interference](studies/memory/horizons/RESULTS.md) · [Ordered training](experiments/ordered-memory/) |
| Can a network learn to use a clock or an address? | [Shear and reflection](studies/operators/transformations/RESULTS.md) · [Controlled rotation](experiments/controlled-rotation/) |

The rotation study is independent of the memory paper. Four seeds in this snapshot reached 131,072 updates. Direct four-choice answers remained near chance. [Interim report](experiments/controlled-rotation/retrieved/INTERIM.md)

## Check the evidence

Run `python verify.py` from the repository root with Python 3.10+ and NumPy. It checks source hashes and evaluation coverage, recomputes paired decisions from archived predictions, and prints the table above. No GPU or network access is needed.

This is a working research collection. The [earlier technical report and operator validation](https://github.com/Titanium-dioxides/local-activity-traces) remain in their original repository. The [study index](studies/README.md) describes what was retained from earlier experiments.
