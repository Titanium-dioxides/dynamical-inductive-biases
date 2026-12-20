# 四层 Transformer 的跨层梯度路由

将文件解压到同一目录。依赖 PyTorch。下例使用与实验等宽的四层网络，输入为词嵌入与位置嵌入之和。示例使用随机张量检查接口。训练时按自己的任务接上预测头与损失函数。

```python
import torch
from torch import nn
from layer import CompactEncoderLayer
from transplant import StageRouting

device = "cuda" if torch.cuda.is_available() else "cpu"
blocks = nn.ModuleList([CompactEncoderLayer(128, 4, 512) for _ in range(4)]).to(device)
routing = StageRouting(mode="extracted").to(device)
h = torch.randn(2, 17, 128, device=device)
mask = torch.ones(17, 17, dtype=torch.bool, device=device).tril()
routing.set_step(0, 1024)
out = routing(blocks, h, mask)
out.square().mean().backward()
```

每次训练前向前用 `routing.set_step(completed_steps, total_steps)` 指定已完成的更新数和总更新数，从 0 开始。梯度累积时同一步内不要切段。恢复训练时重新设置进度。保持路由表为 float32，混合精度请用 autocast。路由器无可训练参数。优化器只需管理原模型的参数。

- `extracted` 使用九段关系表，`uniform` 仅保留每阶段跨层平均强度。
- `fixed` 使用时间平均的关系矩阵，`constant` 将时间和跨层关系全部平均。
- `peak_scalar` 全程使用减弱最强阶段的平均乘数，约 0.7374。只在配对检索上做过事后检验。
- `backwards` 倒放时序，`amplify` 调换干预符号。
- `disabled`、路由器的 `.eval()` 或 `torch.no_grad()` 关闭干预。推理也可以直接依次执行四个块。

模块只改变反向传递，不能用作原损失的精确导数。前向保持相同指相同权重、输入、随机状态下的比较，参数更新后模型输出通常会不同。表经六层到四层的深度映射，目前只验证过四层接口。请保留同目录的 table.json。
