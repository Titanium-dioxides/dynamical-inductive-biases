# 多尺度活动惯性的轮换实验

> 系列研究存档。文中的实验包指原始运行环境。本仓库保留选定代码、图表与结果，详见[收录范围](../../README.md)。

本目录是上一阶段 [local-activity-traces](https://github.com/Titanium-dioxides/local-activity-traces) 的独立扩展。先读 RESULTS.md，复算使用同一目录下的 runs。所有任务在评估时按场景清零状态，逐句更新，查询只读。跨事件没有明文或 KV 缓存。

## 复算与复训

复算需要 Python、NumPy，绘图另需 Matplotlib 和支持中文的字体。解压复现包后在目录内执行。精简结果包不含 runs。

```sh
python verify.py
python analyze.py
python plot.py
python replay_plot.py
```

正式训练使用 FLD 上的 RTX 4090、PyTorch 2.15.0+cu132、NumPy 2.5.5 和 Python 3.12.3。新训练请复制脚本和 PLAN.md 到独立空目录，避免已有结果被覆盖。下列命令按 Bash 语法书写。GPU 训练采用 CUDA Graph、融合 AdamW 和 BF16，迁移软硬件可能产生浮点差异。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
for w in 64 128
do
  WIDTH=$w python check.py
  WIDTH=$w python train.py runs
  WIDTH=$w python diagnose.py
  WIDTH=$w python probe.py
done
export WIDTH=64
python clocktask.py
python orbits_test.py
for k in 0 1 2
do
  PART=$k python replicate.py
  PART=$k python flip.py
done
PART=0 python track.py
python analyze.py
python plot.py
python replay_plot.py
```

verify.py 对归档结果执行字节检查。新训练生成的归档无须匹配原始文件的 SHA-256。diagnose.py 和 probe.py 会等待所需的训练检查点。flip.py 等待各自的复验结果。track.py 重跑第一组复验并在固定测试集记录进度。训练日志保留模型顺序，每 3 个相邻模型共享初始化，每 3 个种子一批。表中 accuracy、D、phase、count 等量使用小数，正文用百分比和百分点。

## 目录与诊断定义

- 主实验脚本是 model.py、train.py、diagnose.py、probe.py。模型顺序为关闭跨事件读取、普通关系惯性、慢速边衰减旋转。三层，头宽 32，FFN 宽为模型宽度的三倍。每 256 步沿用上一轮活动稳定性控制器更新三尺度混合权重。off 只屏蔽读取，三组运行在同一图内，无法由此测算独立吞吐收益。
- memory.csv 包括不同干扰长度的 top-1 命中、归属、同答、两人都对、四问全对、单问二选一和双世界诊断。halt 和 reverse 在重放全部历史时取消或反向旋转。swap 在提问前跨世界交换所有层的慢速边。reset 把状态清零。history.csv 为训练中每 1,024 步的均值。frozen_probe.csv 对冻结语言模型的固定问题输出的 40 个 logits 拟合带截距的岭回归。每个种子用 512 条新场景的历史长度 16–47 拟合，另 256 条测试。permuted 将计数标签在相同历史长度跨场景错配。
- gradient.csv 对每个检查点的 12 个固定保留批次，用地点交叉熵分别求完整梯度和截断历史写入梯度，两次前向 logits 逐元素相同。每层只分析 FFN 第一投影。history_ratio 为两者之差的范数除以完整梯度范数，cosine 为两者夹角余弦，direct_history_cos 为直接梯度与差向量的余弦。grad_over_w 为训练梯度对更新后权重的范数比，adam_over_w 是未校正 Adam 方向的相对范数，均每 32 步取样并在最近至多 4,096 步平均。stability 为相邻活动协方差投影窗口余弦，slow 是该层慢速权重。诊断不更新训练参数。
- clocktask.py 复用语言模型的三种机制，另行从头监督训练。orbit.py 和 orbits_test.py 比较全固定转角、单个自适应门和直接给定标记的正对照。bank.py 和 replicate.py 在九个新种子上比较全固定、每层单门和每层六门。后两组共享同样的状态维度。单门与六门的输入来自已有 FFN 通道，均无额外门控参数。timing.csv 给出分段准确率，gates.csv 给出按位值分组的平均门值。first_bit.csv 在首位不同、其余完全相同的历史上检查计数。plus_one 只要求两个预测模 16 相差一，both 还要求两个都答对。
- PLAN.md 仅涉及早期确定的主比较和机制问题。后来的环绕更新、九种子复验、首位翻转和轨迹重放都是探索性实验。两项辅助任务共享明确标签，使用固定的等权三尺度读出。重复运行和初始正对照均不计入九种子主复验。
