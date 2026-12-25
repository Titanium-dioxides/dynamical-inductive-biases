# 神经网络自组织的动力学归纳偏置

张泽壑（Zehe Zhang） · 吉林大学  
[English](README.md) · [研究索引](studies/README.md) · [复现说明](REPRODUCE.md) · [中文博客](docs/blog.zh.md)

[研究备忘录 · 活动依赖惯性、记忆的自组织与时间并行训练（2026 年 12 月 22 日）](docs/memos/2026-12-22-adi.md)

**[实验报告 · 完整上下文中的活动依赖惯性与记忆分工（2026 年 12 月 23 日）](studies/memory/adi-j1-2026-12-23/)** · [逐种子数据](studies/memory/adi-j1-2026-12-23/data/) · [复核脚本](studies/memory/adi-j1-2026-12-23/verify.py)

如果把训练网络比作培育一棵树，我们可以研究树的基因，也可以设计它脚下的土壤。假设一条根刚从某处吸收过养分，下一次经过那里时就更容易再次获得养分。长期生长之后，根系会形成怎样的分工？

这个系列研究的问题是，**一次计算，应该怎样改变下一次计算发生的条件？**

## 活动依赖惯性：一种促进记忆涌现的动力学归纳偏置

*Activity-Dependent Inertia: A Dynamical Inductive Bias for the Emergence of Memory*

**[预印本 v1.1](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.1)** · [英文全文](papers/emergence-of-memory/preprint-v1.1/ADI-v1.1-en.pdf) · [中文摘要与更新说明](papers/emergence-of-memory/preprint-v1.1/) · [LaTeX 源码](papers/emergence-of-memory/preprint-v1.1/ADI-v1.1-en-source.zip) · [引用](papers/emergence-of-memory/preprint-v1.1/citation.bib)

架构赋予状态以持续性，学习赋予这种持续性以功能。延长训练后，12 次 ADI 训练中有 3 次实现了选择性双键检索。本版进一步通过时钟对照与视觉追踪干预，研究记忆如何参与后续计算。

[上一版 v1.0](https://github.com/Titanium-dioxides/dynamical-inductive-biases/releases/tag/v1.0) · [中文全文 v1.0](papers/emergence-of-memory/preprint-v1.0/ADI-v1.0-zh.pdf) · [v1.0 数据与复核](papers/emergence-of-memory/preprint-v1.0/)

**[逐词元惯性实验报告 · 2026 年 12 月](studies/memory/token-inertia/)** · [逐种子结果](studies/memory/token-inertia/data/behavior.csv) · [分析脚本](studies/memory/token-inertia/analyze.py)

四任务实验中，M1 续训 8,192 步后在 GINC 上的首词准确率达到 45.90%。两个种子的慢通道效应都集中在第 4 层。固定最近 16 条记录后，打乱更早记录的顺序对预测影响很小。

### 早期句级痕迹实验

[英文 PDF](papers/emergence-of-memory/On-the-Emergence-of-Memory.pdf) · [中文稿](papers/emergence-of-memory/DRAFT.zh.md) · [数学描述](papers/emergence-of-memory/MATH.zh.md) · [实验协议](experiments/ordered-memory/PROTOCOL.md) · [逐种子结果](papers/emergence-of-memory/manuscript/data/ordered.csv)

模型读完一句合成故事就丢弃明文和注意力缓存。前馈层留下局部活动与协作关系的痕迹。读到下一句时，这些痕迹调整成对通道的相对增益。训练只用下一词预测损失。测试时冻结全部参数，痕迹继续变化。

**模型会使用过去的信息，但人物归属仍然容易丢失。** 在论文收录的前 6 个种子中，训练时保持同一故事连续的模型，测试时保留痕迹能答对 23.52% 的新批次首句地点，清空痕迹后为 7.29%。把相同事件的先后次序交换，插入 32 句干扰，然后用相同问题分别询问两段历史。连续训练组的 6,912 对问题中，没有一对两边都答对。

![时间尺度、地点预测与绑定的训练曲线](papers/emergence-of-memory/figure1.png)

计划共 12 个种子。主实验快照截至 393,216 步，另列 95101 号种子至 589,824 步的探索性续训。当前结果尚不能确立自适应混合优于固定混合。

## 沿着问题阅读

1. [从已训练模型寻找可迁移的计算关系](studies/discovery/binding_probe/)。哪些行为能被提取，换任务之后还能执行吗？
2. [从梯度共享到跨层分工](studies/learning/roles/RESULTS.md)。在[持续遇到新规则](studies/learning/continual/RESULTS.md)时，动态耦合能否超过固定衰减？
3. [从短时活动延续到跨批记忆](experiments/ordered-memory/)。能否区分历史敏感性、内容保留和关系绑定？
4. [从剪切、反射到上层控制的旋转](experiments/controlled-rotation/)。在专门训练下能够实现的寻址，会不会仅从语言预测训练中出现？本次快照有 4 个种子达到终点，直接作答接近四选一机会水平。

仓库根目录运行 `python verify.py` 可用 CPU 核查论文数据和两组实验源码。早期实验的收录范围见[完整索引](studies/README.md)。[原技术报告仓库](https://github.com/Titanium-dioxides/local-activity-traces)独立保留。
