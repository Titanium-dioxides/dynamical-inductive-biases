# Activity-Dependent Inertia: A Dynamical Inductive Bias for the Emergence of Memory

**Zehe Zhang · Jilin University**
Preprint v1.0 · 24 December 2026 · Not peer reviewed

[English PDF](ADI-v1.0-en.pdf) · [中文预印本](ADI-v1.0-zh.pdf) · [中文实验报告](REPORT.zh.md) · [BibTeX](citation.bib) · [Release](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.0)

A local trace can amplify a response when the same channel becomes active again. The architecture specifies this rule. Training shapes which events the network retains and which later decisions depend on them.

**Two routes to the same decision.** Two scalar models solved 11,013 held-out rule pairs in common. On 9,924 pairs, swapping the reminder keys and values transferred the answer only in one model, while swapping query traces transferred it only in the other. Moving the target reminder earlier left just 11 jointly solved pairs.

**A boundary on recall.** All twelve ADI runs trained with variable timing transferred the marked value on every scene of the final trace probe. After training on two valid writes, none of twelve fresh ADI runs solved a complete quartet crossing key assignments and queries. One of the two Mamba controls did so on 96.39% of quartets.

## Source and verification

[English LaTeX](ADI-v1.0-en-source.zip) · [中文 LaTeX](ADI-v1.0-zh-source.zip) · [Checksums](SHA256SUMS)

Unpack the selected source in its own directory. Compile the English manuscript with `pdflatex main.tex`, `bibtex main`, then run pdfLaTeX three more times. Use `xelatex main.zh.tex` and `bibtex main.zh` for Chinese, repeating XeLaTeX three times. The Chinese edition uses Times New Roman, Arial, SimSun, SimHei, KaiTi and Microsoft YaHei. Both packages include vector figures. The two PDFs and their sources use the same data snapshot.

Run the checks below with Python 3 and NumPy, from this directory or the extracted evidence archive.

```sh
python verify.py
python verify_unroll.py
```

The first script checks reported counts, paired interventions, grouped uncertainty for the two-route comparison and the 512-scene key-selection panel. The second compares Eq. (6) with the online update. The [sampler](next_sampler.py) and [test generator](tasks.py) construct the matched single- and double-marker tasks. This release supports reanalysis of selected results. It does not package checkpoints or the full training environment.

## Evidence index

| File | Unit and interpretation |
|---|---|
| [Decision arrays](data/decisions.npz) | Per-pair or per-scene success masks, family indices, intermediate-answer contrasts and vocabulary predictions for the key task. No pickle or model weights. |
| [Order](data/order.csv) · [routes](data/routes.csv) | Table 12, 4,096 held-out families. All three scalar and unmodulated seeds. Pooling was incomplete on this panel at the cutoff. Transfer counts require both native answers correct. |
| [Reminder interventions](data/reminders.csv) | A separate 2,048-family sample. Three architectures, three seeds, two orders and four masks. Bits denote target and other reminders. |
| [Longitudinal probes](data/longitudinal.csv) | Table 13. A is fixed timing, B is variable timing. Counts refer to 108 scenes reused across four checkpoints. |
| [Key selection](data/binding.csv) | Table 14. Here A is single-marker training and B double-marker training. Both are tested on both marker settings. The columns correct, four, eight, same_answer and cleared are fractions. |
| [Tracking](data/vision.csv) | Table 15. Counts over 4,096 video pairs. Test is the original set. A–D use fresh scenes with intact state, recomputed K/V, swapped traces and both interventions. |
| [Timing](data/clock_checked.csv) · [delay](data/delay_checked.csv) · [early probes](data/probe_checked.csv) | Earlier checked summaries underlying the timing controls, delayed-recall plots and selected cross-section. |
| [Reference models](data/memory-comparison.csv) · [cooperation](data/cooperative.csv) · [roles](data/roles.csv) · [calibration](data/evidence.csv) · [case study](data/context_checked.csv) | Additional tables for the original experiments. The single-model case study overlaps with the order panel. |

Data keys S and N4 refer to scalar ADI. U2 pools head contributions, H8 separates heads. L2, spread and all indicate placement. In the tracking files a final digit gives depth. Off is the unmodulated control. Seeds are repeated across conditions. A new panel evaluates the same weights on new examples.

The earlier [sentence-level study](../On-the-Emergence-of-Memory.pdf) used a different architecture and protocol.
