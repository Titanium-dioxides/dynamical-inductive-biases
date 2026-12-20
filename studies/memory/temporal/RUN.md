# 复现方法

在本目录执行。可直接用浏览器打开 temporal.html，无需联网。页面包含种子 85101 的 256、4,096 和 24,576 步自适应权重。切换训练步数会重播初始事件。两个面板共用一套模型，每个面板有独立的活动状态。默认先问阿禾，点交换后再清空。自选事件可用于寻找模型失败的条件。干扰按钮使用固定序列，正式统计采用随机生成的配对经历。

## 核对已保存的实验

训练用 NVIDIA GeForce RTX 4090、Python 3.12.3、PyTorch 2.15.0+cu132、NumPy 2.5.5。下列统计只需 Python 与 NumPy。源码散列按字节校验，请保留原始换行。完整压缩包包含所有检查点、逐题首选和两个候选的 logit 差。数据由 stories.py 按种子生成。

```bash
python -B analysis.py --full
python -B plot.py
python -B demo_data.py
python -B make_demo.py
node test.js
```

第一条命令重新生成训练事件核对散列，并核对 60 份检查点、各模型评估结果和正式实验方案，重算主表，正常结束显示 8064 rows verified。最后一条用 Node.js 独立核对浏览器版的首选词和只读性质，预期 1,008 次预测、零处不一致。浏览器使用 JavaScript 数值计算，不能保证任意输入都逐位复现 GPU 浮点结果。

## 重做 GPU 探针

```bash
python -B check.py
python -B diagnose.py
python -B binding.py
```

diagnose.py 输出重复物品干扰与通道重用。binding.py 输出三人排列和逐层交换。两者使用已训练的模型，只运行前向计算。

## 从头训练

请在新的空目录复制 plan.json、protocol.md 和所有 Python 文件，创建空 runs 目录。使用支持 CUDA Graph、BF16 及 fused AdamW 的 GPU。三个批次可以依次执行。保留原始方案时不要执行 launch.py freeze，已完成的种子会被跳过。实际运行使用三个进程并行，各进程内四种方法沿模型维度批算，参数、梯度和优化器状态彼此独立。

```bash
python -Bu launch.py 0
python -Bu launch.py 1
python -Bu launch.py 2
python -B analysis.py --full
python -B diagnose.py
python -B binding.py
python -B plot.py
```

未强制跨软件版本和硬件的逐位确定性。复跑会产生自己的校验记录。训练步数、数据和方法在 plan.json、protocol.md、train.py 与 model.py 中给出。

## 文件索引

| 文件 | 内容 |
|---|---|
| decision.csv | 主判据与方法比较，positive 表示 12 个种子中差值为正的数量 |
| per_seed.csv、estimates.csv、paired.csv | 逐种子结果、均值与区间、种子内配对差 |
| layers.csv | 各层混合系数、首次允许更新的步数和次数 |
| probes.csv、probe_seeds.csv | 候选重复干扰和通道重用 |
| binding.csv、binding_seeds.csv | 三人排列与逐层状态交换 |
| runs/train_*.npz | 训练损失、物品准确率、每窗口的门控记录与训练流摘要 |
| runs/net_*.npz | 同一种子下四个模型的参数，顺序为普通、单尺度、等权、自适应 |
| runs/scores_*.npz | 两种任务的逐题预测、候选差值、标签和最终检查点的干预结果 |
| runs/verified_*.json | 文件及训练方案散列 |
| run0.log 至 run2.log、finish.log、check.log | FLD 日志 |

表格中 acc、wrong、D、all4 使用 0 到 1 的比例单位，D 最低可为 −1。order 为相同四句话的两种顺序，once 为每人只出现一次，delay 为插入的干扰句数。pair_pref 为当前物品 logit 大于另一物品的占比，gap 为这两个 logit 的平均差。主表中的 shuffle 对每层各尺度进行同一个通道循环移位。
