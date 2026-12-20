# 单系数 Transformer 编码器

仅需要 PyTorch。本例验证环境为 Python 3.12、PyTorch 2.6.0+cpu。把 layer.py、packed.py、rule.py 放在同一目录，运行 python layer.py 即可做 20 步独立冒烟测试。作为包使用时保留 __init__.py。该版本已内置来自 COGS 编码器的常数，无需下载权重或准备 COGS 数据。

~~~python
import torch
from layer import CompactEncoderLayer, LocalStep

model = torch.nn.Sequential(
    CompactEncoderLayer(width=96, heads=4, hidden=128),
    CompactEncoderLayer(width=96, heads=4, hidden=128),
)
opt = torch.optim.AdamW(model.parameters(), lr=.0025, betas=(.9, .98),
                        weight_decay=.01, foreach=True)
rule = LocalStep(model)

# 用自己的任务替换这里的示例输入和损失
for _ in range(20):
    x = torch.randn(32, 8, 96)
    opt.zero_grad(set_to_none=True)
    loss = (model(x) - x.tanh()).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    rule.step(opt)
~~~

1. 每层为预归一化自注意力和 GELU 前馈残差，Q、K、V 合并投影，无 dropout。输入形状为 [批量, 长度, 宽度]，位置编码、任务嵌入和任务头由上层提供。单层支持可广播到 [批量, 头数, 长度, 长度] 的注意力掩码，布尔 True 表示允许关注。宽度与前馈隐藏维度均须是 16 的倍数，宽度也须能被头数整除。
2. 在模型移到目标设备后构建 LocalStep，将受控编码器层列表传入。外层有嵌入和任务头时，优化器应包含全部模型参数，LocalStep 只接收编码器层。调用 rule.step(opt) 前完成反向传播和裁剪，它内部会调用一次 AdamW.step()。直接使用 opt.step() 可得到无偏置的合并投影对照。
3. 只支持单组稠密 FP32 AdamW，所有受控权重都要有梯度且使用相同宽度。未测试 AMP、分布式训练、稀疏梯度或 GPU 加速效果。每 8 步根据已有动量重建局部关系，第 10 步起在偶数步施加更新修正。组内 16 个通道等范数更新，合计仍保留整个投影的更新范数。默认 α = 0.6476257503032684。实际运行时间取决于硬件和张量布局。
4. 保存训练断点时一同保存模型、优化器和 rule.state_dict()，恢复时按相同结构创建三者，在相同设备上分别 load_state_dict，按需恢复数据顺序与随机状态。推理只需模型权重。隐藏层为 128 的独立创建和从 192 截取的初始化分布匹配，但不会重现同一组随机数，严格复现需使用实验脚本。
