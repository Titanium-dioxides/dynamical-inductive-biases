# 在没有规则类别标签时移植上下文里的关系

## 实验问题

给定两组示例，能否从冻结模型提取一个可复用的改变量，使接收方在新输入上遵循来源的规律？这里把“未见”限定为拟合提取器时没有出现过的规则或任务族。基础模型为 Qwen3-0.6B。没有条件证明它在预训练中从未接触过相应概念。

[检验计划](plan.md)在第一次拟合前写入。[主实验汇总](report_0.csv)和[新种子复测](report_1.csv)可以用 [report.py](report.py) 从每道题的预测重算。equalmin 和 equalmax 是观察普通排序结果后追加的匹配对照。复测只换样本，沿用同一份 [448 个冻结系数](gates.csv)，没有根据留出任务调参。

## 提取器

对每个上下文 C，在三个示例的答案 token 位置取每层每个 KV 头的 V 并求均值，记作 M(C)。再把三个示例的输入循环移动一格，保留输出、顺序和格式，得到 C′。计算 P(C) = M(C) − M(C′)。这项差异也可能含有句子变得不一致所带来的影响。

每层每个 KV 头共享以下形式。a 和 b 是该头的两个标量，在所有任务之间共用。

    F(C) = a × M(C) + b × P(C)
    Δ = F(来源) − F(接收方)
    V接收方的每个示例答案位置 += Δ

K、原始文字和模型参数保持不变。Δ 在读取新问题前计算。两次查询各自复制同一份已修改状态，互不影响。每段上下文有三个示例，假定知道示例边界且每个输出只有一个 token。每段的实际信号有 28 × 8 × 128 个数，448 是学习的系数个数。这套接口没有延续上一轮的二维限制。

- 只在加一与减一、三词取首与末两组任务上训练。每组四批，每批 12 对上下文，每对两个新输入。Adam 更新 16 次，学习率 0.115。让编辑后预测接近来源模型在相同输入的全词表预测，温度 1.25，另加 0.01 倍系数均方。完整训练日志见 train.json（原实验附件，未收录）。
- 优化器没有规则编号、给定正确答案或任务类别输入。示例本身含有输入输出对。样本生成、模板、答案位置和“来源是模仿对象”提供了结构信息。没有进行无监督文本分段。权重初始化为 a=1、b=0，即普通平均 V 差。
- 正式评估更换提示前缀为 Item 和 Case。每任务 24 对 × 2 问，按全词表首选 token 计分，来源和接收原规则对同一问题要求不同答案。主方向是来源写到接收，两个配对例子方向相反时复用同一组数字，不视为独立观测。
- step2 是加二或减二覆盖相反方向的一步运算。middle 是取中间词。rank 是取最小值覆盖取最大值。geo 是按国家输出首都覆盖居民称谓。code 是临时随机字典，例子用三个键，问题复用键但更换干扰词，属于检索对照。shift 和 slot 是已见任务族的新样本。
- equalmin、equalmax 强制示例两边的三个答案相同且顺序相同。每边答案在输入的左、中、右位置各出现一次。两个查询的最大最小值都不等于任一示例答案。两边的其余输入数字分布仍有差异，不能排除相对大小的统计线索。

## 指标和文件

每任务的 JSON 存三对来源示例、三对接收示例以及两个问题。CSV 存全词表第一名、是否命中目标、是否保留原规则、目标减原答案的 logit 差。文件后缀 0 为首轮，1 为复测。

|汇总列|解释|
|---|---|
|direct / base / old|原来源正确数、接收方事先符合目标的次数、接收方按原规则答对的次数|
|raw / raw15|不拟合，使用 1 倍或 1.5 倍平均 V 差|
|relation / learned_raw|只用 P 差或只保留学得的 a 项|
|learned|完整提取器|
|shuffled / reversed_dims|先打乱来源输入输出配对再提取，或将每头向量的维度顺序反转以保持范数|
|eligible / conditional|两边各自原本都正确的次数，以及其中成功切换的次数|
|both / pairs|一组中两个新问题同时符合目标的组数及总组数|
|same_base / same_edit / same_preserved|双方同规则时，修改前正确总数、修改后正确总数，以及两次都正确的次数|
|clean_answer_absent|目标答案没有在任一示例输出中出现的次数|
|gap_pp / low / high|完整提取器减对应对照，按上下文对重抽 5000 次的百分点差和 95% 区间|

所有区间仅包含当前生成器内的样本波动，不覆盖模型选择、训练随机性或多重比较。扰乱配对也会使示例变得反常，单独胜过此项不能证明模型抽象出了规则。原来源直接预测代表行为参照，不构成上限。

## 复现

本机运行下列命令。单个示例用标准逐次推理，主测试用 [batched.py](batched.py) 逐层合并多个条件以减少内存消耗。

~~~powershell
.\relation_probe\demo.ps1
py -B relation_probe/report.py
py -B relation_probe/report.py --rep 1
~~~

仅重算统计不需要模型。重新运行以下实验会覆盖同名结果。使用上一轮的模型目录和 CPU 环境，Python 3.12，torch 2.6.0+cpu，transformers 4.53.3，BF16。加载器在 [上次实验](../binding_probe/qwen.py) 中验证模型文件。若使用独立环境中安装的依赖，可以省略 PYTHONPATH 配置和 -S。

~~~powershell
$q = "$env:USERPROFILE\.cache\binding_probe\Qwen3-0.6B"
$env:PYTHONPATH = "$q\deps;$env:LOCALAPPDATA\uv\cache\archive-v0\muQ9n0gCrNbX9VyN"
py -B -S relation_probe/learn.py
py -B -S relation_probe/evaluate.py
py -B -S relation_probe/evaluate.py --tasks equalmin equalmax
py -B -S relation_probe/evaluate.py --rep 1 --tasks rank middle step2 equalmin equalmax
~~~

拟合代码在 [learn.py](learn.py)，题库在 [tasks.py](tasks.py)，测试流程在 [evaluate.py](evaluate.py)。测试使用的 gates.pt 文件 SHA-256 为 e3da75c59e29b86cd0033e0a348f7808a287571beb72678c61e4780d553763f9。
