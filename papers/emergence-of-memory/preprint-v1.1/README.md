# Activity-Dependent Inertia: A Dynamical Inductive Bias for the Emergence of Memory

**Zehe Zhang · Jilin University**

Preprint v1.1 · 25 December 2026 · Not peer reviewed

[English PDF](ADI-v1.1-en.pdf) · [LaTeX source](ADI-v1.1-en-source.zip) · [BibTeX](citation.bib) · [Checksums](SHA256SUMS) · [GitHub Release](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.1)

The architecture provides persistence. Learning gives it a function.

A local trace can persist while a channel is silent and amplify its response when the channel becomes active again. We study when a network learns to use that trace to select a past event, and how the selected information can guide later computation.

## What changed since v1.0

**Selective retrieval.** At 65,536 updates, none of twelve ADI runs solved a complete two-key scene. After training continued to 262,144 updates, three runs solved complete scenes on both evaluation panels. Each success required eight correct predictions across changes of key assignment, write order and query. The best ADI run solved 444 of 576 held-out families. The two Mamba comparison runs solved 576 and 565.

**Channel contributions.** In a separate matched experiment on GINC, changing the clock altered which channels supported predictions at different positions. Equalizing the immediate feed-forward output displacement reduced the mean contrast from 1.284 to 0.078 nats. Whether an activity-dependent clock also increases the likelihood of learning two-key retrieval remains open.

**Influence on later computation.** In four-layer visual tracking models, restoring the final layer’s original attention keys and values after recomputing the earlier frames recovered 13.74 percentage points of paired accuracy with scalar traces and 10.50 with pooled traces. All six runs improved. The original cue remained available throughout.

## 中文摘要

**架构赋予状态以持续性，学习赋予这种持续性以功能。** 在双键检索中，外部能解码的信息，模型未必能按查询键自行调用。在视觉追踪中，交换当前痕迹的影响较小，早先受它调制的注意力表征仍能影响判断。

与 v1.0 相比，本版将双键检索训练从 65,536 步延长至 262,144 步。12 次 ADI 训练中，3 次在两套评估上都出现了完整检索，另 9 次未达到这一标准。时钟对照与视觉干预分别检验了通道分工和早期活动对后续计算的影响。活动时钟对双键检索的独立贡献仍待验证。

本版全文为英文。可另阅[上一版中文全文](../preprint-v1.0/ADI-v1.0-zh.pdf)及 [v1.0 归档](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.0)。上一版的实验结论对应当时的训练时长。

## Rebuilding the paper

Extract the LaTeX archive and run `tectonic main.tex` from the extracted directory. The archive contains the manuscript, bibliography, style files and four vector figures. It is a typesetting package. The earlier [evidence archive](../preprint-v1.0/) covers v1.0 only. The procedures and per-run results for this revision are in the paper and its appendices.

To verify downloaded files, run `sha256sum -c SHA256SUMS` alongside the three listed files.
