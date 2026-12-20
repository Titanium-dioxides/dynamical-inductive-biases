# 训练时的路径惯性

> 系列研究存档。文中的实验包指原始运行环境。本仓库保留选定代码、图表与结果，详见[收录范围](../../README.md)。

轻量包含 inertia.py、moment.py、velocity.py 和本说明。依赖 PyTorch。三者都是按 FFN 通道分配原优化器建议的更新量，不注册可训练参数，不改变推理接口。当前实现用于相同宽度的两层 FFN，FP32 权重和普通稠密 AdamW 状态。请勿在梯度累积的每个微批都使用一次。梯度裁剪、反缩放应先完成，确保优化器确实执行这次更新。混合精度跳过更新、分布式分片和有门控的三矩阵 FFN 尚未验证。

```python
import torch
from torch import nn
from inertia import PathInertia

ff = nn.Sequential(nn.Linear(128,512), nn.GELU(), nn.Linear(512,128))
opt = torch.optim.AdamW(ff.parameters(), lr=.0015, betas=(.9,.95))
rule = PathInertia([(ff[0].weight,ff[2].weight)], mode='multi', strength=.35)
for step in range(32):
    x = torch.randn(8,64,128)
    a = ff[1](ff[0](x))
    y = ff[2](a)
    opt.zero_grad(set_to_none=True)
    (y-x).square().mean().backward()
    gain, alignment, _ = rule.before([a])
    opt.step()
    rule.after(gain if step >= 16 else torch.ones_like(gain))
```

多层模型中将每个 FFN 的权重对和激活按同一顺序传入。激活为投影回残差流之前的三维张量。恢复训练时还需恢复 rule.trace。若要完全复用 AdamW 状态，用 velocity.Velocity 或 moment.MomentInertia 代替 PathInertia，并以 `gain, alignment = rule.before_step(opt)` 替换 before。它们无须另存 trace。实际实验使用 192 步热身，示例只演示 API。

## 完整实验包

离线复核只需 Python、NumPy。在 inertia 目录执行 `python -B verify.py`。脚本从逐批损失、监测点和重点通道集合重建表格与图，核对协议与代码哈希、种子配对、相同输入与初始点、步长误差、历史替换的共同首步。记录不含语料与模型权重。

服务器工作目录为 `.`，沿用 `.` 下的训练分词、分篇长度和 parquet 文件。完整重新训练需要 CUDA、PyTorch、scikit-learn、PyArrow 和 NumPy。将脚本和 Markdown 复制到新目录。以下命令顺序执行，两个 worker 也可在不同空闲设备上分别启动。保留原来的换行，避免文件哈希变化。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B prepare.py
python -B train.py >check.log
python -B run.py freeze
python -B second.py plan
python -B third.py plan
python -B repeat.py plan
for job in run second third repeat
do
  python -B "$job.py" 0
  python -B "$job.py" 1
done
python -B counter.py
python -B bench.py
python -B verify.py
```
