# 局部动力操作实验

> 系列研究存档。文中的实验包指原始运行环境。本仓库保留选定代码、图表与结果，详见[收录范围](../../README.md)。

本实验对应[上一阶段公开代码](https://github.com/Titanium-dioxides/local-activity-traces)之后的独立探索。先读 RESULTS.md。主实验在正式训练前记录于 PLAN.md。混合架构、历史等价类穷举、近似平局和交换单组状态属于后续分析。每个原始模型都是单独学习的一组权重，跨架构配对初始化，无跨模型梯度。一个实验批次同时处理三种子乘六组模型。54 个单一操作模型和 54 个混合模型共使用同一组九个独立种子。

## 复算

完整包解压后进入 operators。用 Python 与 NumPy 执行以下两条命令。第一条核验训练源码和全部原始数据摘要，第二条从预测数组重新生成 CSV。画图另需 Matplotlib 和中文字体。精简包不带原始数组，可直接读表或运行 figures.py。

```sh
python verify.py
python summarize.py
python figures.py
```

## 重新训练

新建工作目录并只复制脚本和 PLAN.md。使用可运行 BF16、CUDA Graph 和 fused AdamW 的环境。FLD 使用 RTX 4090、Python 3.12.3、NumPy 2.5.5、PyTorch 2.15.0+cu132。浮点差异可能改变硬门的分支。下面是 Bash 重训命令，默认宽度 64。此时 verify.py 的归档字节摘要不适用于新训练。

```sh
export WIDTH=64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for k in 0 1 2
do
  export PART=$k
  python ops.py
  python mixed.py
  python test_ops.py
  python test_ops.py mixed
  CUDA_VISIBLE_DEVICES='' python finite.py
  python challenge.py
done
python summarize.py
python figures.py
```

正式主实验启动后修正了 test_ops.py 的控制台随机题汇总维度并增加混合实验入口。原有主评估数组的计算没变，最终表格直接从数组生成。原始训练入口不传入步数，带数字的命令仅用于小规模冒烟测试。评估脚本会等待对应权重。输出目录中 runs 为主试验，mixtures 为补充试验。三个目录编号分别包含种子 92601–92603、92604–92606 和 92607–92609。每个 net 文件包含同一组 18 个模型和初始化门表。推理按事件更新，同一问题不改变状态。

## 数据说明

- scores.csv 每个种子、架构、训练步数、干预方式和测试长度一行。more 表示 A 数量是否严格超过 B，parity 是 A 次数奇偶，mod4 是 A 次数模 4，order 是在前的 A 与在后的 B 构成的有序对总数的奇偶。both 为首位 AB 与 BA 两个世界都正确的比例，swap_accuracy 为这两条各自计分时的平均准确率。flip 为交换后预测发生变化的比例。perp 将斜轴动作改成可交换的正交动作，rewind 读取初始化门表，base 不干预。noncommute 表示 A、B 动作不交换的状态对比例。saturation 为查询时超出 ±1 的坐标比例。state_difference 是两个世界状态之差的最大绝对值。
- training.csv 每 64 步汇总一次训练集各任务准确率、逐模型裁剪前梯度范数、相较初始化门表发生变化的位比例，以及超出读取范围的坐标比例。不同元素的梯度裁剪前范数按模型独立计算，整体上限为 1。
- classes.csv 只对有符号置换组做穷举，每个等价类权重相同。unique 表示模型可区分的状态数。ceiling 通过把相同状态归组并取每组出现最多的标签得到，假定任意查表读出。accuracy 类列直接使用实际网络的预测。min_gap 为顺序题两类 logits 差的最小绝对值。
- near_tie.csv 两个世界首个事件分别为 A 或 B，后续每三个事件为 A、B、X 的随机排列。长度 16、31、64、127、256、511、1024 均保证数量只差 1。both 要求两个世界都答对。与主试验的独立均匀事件分布不同。
- interventions.csv 混合组在长度 256 的各分块交换。block=0 为原始状态，1、2、3 对应三个连续的 16 对状态。前四个指标在独立随机场景之间错配该分块。order_pair_accuracy 和 tie_accuracy 在配对世界之间交换该分块，两条分别计分。干预可能产生训练分布外的状态。
- 每个 eval 文件中，base 维度为 18 个模型、7 个测试长度、1,152 条历史、4 个任务。三个各 384 条记录的分段依次为随机、开头 AB、开头 BA。标签按三个种子保存。相同测试流的不同前缀不算独立种子。所有 CSV 比例均以 0 至 1 记。
