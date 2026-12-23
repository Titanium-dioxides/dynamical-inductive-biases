# 系列研究索引

[返回首页](../README.zh.md) · [第一篇论文](../papers/emergence-of-memory/) · [复现实验](../REPRODUCE.md)

这里按问题组织了 20 个早期研究目录。每个链接指向该阶段的记录。各组的训练信号、历史长度和评测方式不同，百分数只能在相同协议下比较。

## 一　从已训练模型中寻找偏置

| 记录 | 问题 |
|---|---|
| [Binding probes](discovery/binding_probe/) | 哪些激活变化能够改变模型使用的关系？ |
| [Rule transfer](discovery/rule_probe/) | 示例中的规则能否移到新上下文？ |
| [Relation probes](discovery/relation_probe/) | 提取器能否迁移到未见任务？ |
| [Deliberation](discovery/deliberation/RESULTS.md) | 当前活动能否预判继续计算的价值？ |

## 二　反向传播与学习分工

| 记录 | 问题 |
|---|---|
| [Backpropagation](learning/backprop_probe/) | 已形成的参数结构怎样影响下一次更新？ |
| [Gradient organization](learning/gradient_org/) | 梯度共享关系能否迁移给小模型？ |
| [Plasticity](learning/plasticity/) | 保持前向等价，改变更新关系能否节省样本？ |
| [Adaptive Transformer](learning/adaptive_transformer/) | 通道分化如何接入 Transformer？ |
| [Learned relations](learning/learned_relations/) | 共享与分化的时机能否学得？ |
| [Transfer](learning/cross_bias/) | 同一更新规则能否跨任务迁移？ |
| [Module roles](learning/roles/RESULTS.md) | 排除参数尺度后，怎样测量层间分工？ |
| [Continual learning](learning/continual/RESULTS.md) | 新规则出现后，动态耦合相比固定衰减有何收益和代价？ |
| [Inertia during learning](learning/inertia/RESULTS.md) | 训练路径的重复使用是否具有主题选择性？ |

## 三　前向活动和协作惯性

| 记录 | 问题 |
|---|---|
| [Temporal locality](memory/temporal/RESULTS.md) | 冻结权重后，最近的事件能否影响回答？ |
| [Interference](memory/horizons/RESULTS.md) | 保留相关地点与正确关联人物相差多少？ |
| [Small models](memory/small/RESULTS.md) | 统一后续训练条件，早期偏置还会留下什么？ |
| [Medium models](memory/medium/RESULTS.md) | 延长训练是否使各层偏好和功能分化更明显？ |

后续[原序跨批训练](../experiments/ordered-memory/)有独立的模型实现、实验协议和论文数据。

[完整上下文中的活动依赖惯性与记忆分工](memory/adi-j1-2026-12-23/)汇总 J1 的逐层求解、反事实历史移植、GINC 与 H1 的分量干预，以及六项独立记忆任务的阶段对照。

## 四　算子与条件旋转

| 记录 | 问题 |
|---|---|
| [Cycles](operators/cycle/RESULTS.md) | 轮换惯性能否支持选择性计数？ |
| [Transformations](operators/transformations/RESULTS.md) | 剪切与反射对数量和顺序判断分别有什么影响？ |
| [Controlled actions](operators/actions/RESULTS.md) | 控制读出角度能否改变寻址结果？ |

后续[完整 Transformer 实验](../experiments/controlled-rotation/)仅使用语言预测损失。专门训练过的读出头可以完成某些任务，这与模型自行学会使用语言输出头作答是两个检验。

## 收录范围

这里收录各阶段选定的研究代码、图表和统计表。历史文档中的路径已做公开版整理。原始语料、第三方模型、检查点、部署脚本、环境日志、浏览器演示及多数逐次运行文件未随附。部分历史脚本需要这些外部输入，无法仅凭本目录完整重训。根目录的复核脚本针对两组主实验。早期论文与算子复核另见[原始仓库](https://github.com/Titanium-dioxides/local-activity-traces)。
