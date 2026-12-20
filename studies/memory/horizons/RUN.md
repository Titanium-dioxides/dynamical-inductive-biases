# 三种时间尺度的合成语言实验

工作目录为本文件所在位置。运行环境为 Python 3.12.3、NumPy 2.5.5、PyTorch 2.15.0+cu132 和 NVIDIA GeForce RTX 4090。直接打开 explore.html 可以离线查看统计，无需 Python 或网络。

## 数据核对

完整实验包包括 40 份模型文件，每份包含同一个种子和时间点的六组参数。保留原始文件换行，以免散列检查失败。以下脚本在本目录运行。

```bash
python -B summarize.py --full
python -B recency.py
python -B tradeoff.py
python -B dashboard.py
python -B figure.py
```

这些命令只依赖 Python 和 NumPy。第一条重新生成 8 条训练流核对数据摘要，检查冻结评估时的参数散列、逐题结果、各检查点混合比例和主表。其他命令分别计算按间隔分组的表现，生成交互网页和插图。Linux 下可执行以下额外校验。

```bash
sha256sum -c protocol.sha256
sha256sum -c predictions.sha256
sha256sum -c extras.sha256
```

## 用保存的模型重新评估

将源码与 runs/net_*.npz 复制到新目录并保留 runs 子目录。以下命令使用 CUDA。evaluate.py、association.py、content.py 和 stress.py 各自跳过已经存在的输出文件。缺少必要检查点时，后台评估流程会等待训练生成对应文件。

```bash
python -B check.py
python -Bu evaluate.py
python -Bu association.py
python -Bu content.py
python -Bu stress.py
```

evaluate.py 启动单独的冻结推理进程，每次输入一条叙述。association.py、content.py、stress.py 依次执行换人、换地点和同词干扰与更正。若需要仅用保存的输出重算补充表，以下命令也适用，需安装 PyTorch。

```bash
python -B -c "import association, content, stress; association.summarize(); content.results(); stress.analyze()"
```

## 从头训练

在一个新的空目录中复制全部 .py 文件、view.html.in、protocol.md 和 protocol.sha256。训练分三批，实际在 FLD 同一张卡上用三个进程并行，每个进程内部将六个模型沿独立维度批算。也可以按下列命令顺序执行。无需执行 finish.sh 或 bundle.sh，这两个文件仅用于原始后台任务等待与回传。

```bash
python -B schedule.py lock
python -Bu schedule.py 0 3
python -Bu schedule.py 1 3
python -Bu schedule.py 2 3
python -B check.py
python -Bu evaluate.py
python -Bu association.py
python -Bu content.py
python -Bu stress.py
sha256sum runs/pred_*.npz runs/assoc_*.npz > predictions.sha256
sha256sum runs/content* runs/stress* > extras.sha256
python -B summarize.py --full
python -B recency.py
python -B tradeoff.py
python -B dashboard.py
python -B figure.py
```

训练依赖 CUDA Graph、BF16 和 fused AdamW。跨 GPU 或版本复跑不保证逐位一致。每次运行均生成自己的散列。训练时每步三段独立的 96 句场景，16 个随机姓名中每场景取两人，每个事实初始地点均匀随机，可撞名。每句先按该类概率决定是否换成 15 个其他城市之一。句子包含起始符、人物、谓词、地名和句号。输入前四项，预测后四项。每个模型训练 14,155,776 句，基础参数 128,256 个，逐层自适应另有 9 个分数。学习率 0.0015，AdamW 的两个动量系数为 0.9 和 0.97，权重衰减 0.01。

## 文件索引

| 文件 | 内容 |
|---|---|
| protocol.md、trainplan.json | 评估方案、训练配置和源码校验值 |
| stories.py、trials.py | 训练语言、固定配对测试、按原分布抽取的语言流 |
| model.py、train.py | 前向惯性、并行因果训练和逐层慢速适应 |
| runs/train_*.npz | 损失、准确率、每 256 步的稳定性指标及混合系数 |
| runs/pred_*.npz | 主测试逐题预测、候选 logit 差、读出干预、正常语言流的首选词 |
| runs/assoc_*.npz、runs/content_*.npz、runs/stress_*.npz | 补充测试逐题结果 |
| summary.csv、contrasts.csv | 主要均值、置信区间和配对差 |
| trials.csv、stream.csv、layers.csv | 按任务和间隔拆分、正常语言流、混合比例 |
| swaps.csv、functional.csv、specialization.csv | 分量和层的状态交换、预设分工判据 |
| association*.csv、recency.csv、blind.csv | 只换人名、按实际间隔分组、忽略人名只猜同类上一次地点的基线 |
| content*.csv | 只换地点集合与只换人名的匹配测试、状态干预和条件差异 |
| stress*.csv | 不同地名干扰、同地名干扰及主动更正 |
| tradeoff.csv、within_set.csv、activation_windows.csv | 保持与更正对照、同一批回答中本人减另一人的答题比例、混合比例首次调整时间 |
| *_seeds.csv | 逐种子指标，8 个种子为独立统计单位 |

表中均值和区间用比例单位。文中差异乘以 100，以百分点表示。D 是首选回答落入本经历目标的比例减去落入另一经历目标的比例。locations 对应两人当前地点组成的集合，binding 对应每个人的地点。两项干预和允许的答案数量不同，不宜直接相减解释成遗忘概率。growth 为 49,152 步减 24,576 步。contrast 为模型名时取自适应减对应模型。stress_contrasts 中 distinct 为同词减异词干扰。
