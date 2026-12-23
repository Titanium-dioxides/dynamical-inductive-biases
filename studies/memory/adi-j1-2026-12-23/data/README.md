# 数据口径

[返回报告](../README.md) · [数值复核](../verify.py) · [图形生成](../plot.py)

文件使用 UTF-8，逗号分隔。比率为 0 到 1 的小数，乘 100 得百分数。正确率差乘 100 得百分点。损失及其差值使用自然对数，单位 nat。空白表示该项不适用或未达阈值。每组独立训练，禁止用题数替代训练种子数计算训练稳定性。

## J1

- [j1_trajectory.csv](j1_trajectory.csv) 按种子、训练步、数据切分、任务条件和架构汇总。条件编号请作为字符串读取。首位为是否要求复用开头约定，次位为是否高频切换。11 为主条件。names 与 wording 分别更改 11 的人名组合和开头措辞组合。D2、D4 为读出层。all4 要求第 5 至 8 题全部正确，last 只看第 8 题，nll 在第 5 至 8 题上取均值。
- [j1_events.csv](j1_events.csv) 是 11 条件下测试集八个问题各自的正确率。[j1_intervals.csv](j1_intervals.csv) 是各条件 U2 的 all4 减去 reference 得分，按题族配对重采样 2,000 次。low、high 为 2.5% 和 97.5% 分位数。
- [j1_families.csv.gz](j1_families.csv.gz) 每行为一个种子和一个测试题族。每个数为该题族 16 组初值中通过 all4 的数量，只含主条件。family 是表内序号。核对区间时先在题族内对初值求均值，然后整族重采样。
- [j1_depth_screen.csv](j1_depth_screen.csv) 中 late_superiority 表示在两个末期开发节点，U2 第二层 all4 均严格高于两个对照。各臂名下记录首次连续两个节点均达到 90% 时的第二个步数。earlier 表示 U2 首次达到比两个对照都早。
- [j1_interventions.csv](j1_interventions.csv) 中 init、rule、event 分别改目标刊物的初值、晚班约定和交接前最后一次有效来源。base 为原始历史的末问准确率。clear_loss、mean_loss 为清空或换入训练流平均痕迹后原答案的负对数似然增量。target_loss、other_loss 为置换目标或另一刊物对应痕迹的增量。direction_loss、norm_loss 只改 U2 第二层 FFN 的方向或模长。这些损失在所有题族上平均。changed 为标准答案确实改变的题数，paired 系列只以它为分母。extra 为 paired_both 减 paired_KV。
- [j1_pairs.csv.gz](j1_pairs.csv.gz) 保留测试集主条件第四层的答案改变子集。base 表示原题末问正确，ADI、KV、both 表示该次替换后的末答符合改题标签。两者相乘得到成对成功指示量。该探针每题族抽一个初值，主面板遍历全部 16 种初值。两张压缩表可直接通过 Python 的 gzip 模块读取。

## 分量干预

- [formation.csv](formation.csv) 列出新种子 97303、97304 的纵向结果。n 为首词位置数，accuracy 为首词准确率，nll 为平均负对数似然，gain 为清空历史相对于保留历史的损失增量。
- [components.csv](components.csv) 保留 U2、末条长度为 1 的对照。series 取 old 或 new，分别对应 97301–97302 与 97303–97304。age 是训练步数，dev 与 confirm 分开评估。other 是不同文档或流，earlier 是同一文档或流中较早片段。raw 为原始扰动，matched 按残差变化的二范数匹配。
- damage 为换错分量产生的损失增加，restore 为恢复正确分量带来的损失减少。prefix 与 suffix 分别指前面所有记录和最后一条记录。norm_adv_prefix 为前文模长效应减方向效应，dir_adv_suffix 为末条方向效应减模长效应。interaction 为两者之和。每个区间先对同文档或同流的样本取均值，再按组重采样。两项之和的区间从配对和直接估计。

## 记忆参照

- [memory.csv](memory.csv) 列出原题正确率 hit、每条记录清空后正确率 clear、差值 gain、成对正确率 paired、错误历史对原答案的损失增量 wrong_nll_delta。queries 与 pairs 是各自的分母。仅收录各任务完成全部对照的开发节点，最多 16,384 步。保留整体、Boxes 非空箱和 16,384 步的细分条件。stale 为过时值误答率，set_exact 与 set_clear 用于整箱生成子集。
- [memory_differences.csv](memory_differences.csv) 给出主要开发节点按组配对的差值。reference 为另一模型、自身清空状态 clear 或已知值集合内均匀抽样 bag_guess。seed1 和 seed2 分别对应 97301 和 97302。delta 为两者均值。lo 和 hi 是按流重采样的区间，blocks 为抽样组数。
- [memory_shortcuts.csv](memory_shortcuts.csv) 列出只读最后写入、只读初始内容等固定策略。部分策略显式读取标记或完整历史，用于衡量题目允许的捷径。
