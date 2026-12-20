# 复现与使用

在解压后的 continual 目录，安装 NumPy 后运行 `python -B verify.py`。离线复核无需 GPU。原始 JSON 保留每个监测点的指标与探针统计，没有单独保存学生模型参数。

## FLD 重新训练

需 CUDA PyTorch、NumPy、支持 BF16 的 GPU。复制所有 .py 和 .md 到一个新的空目录。将实验包的 frozen.json 也复制过去以重用既有任务顺序。以下命令在 Linux Bash 下执行，若仅有一张卡可以顺序运行。数据由 stream.py 生成。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B validate.py >validate.log
python -B observe.py {51001..51008}
python -B alias_probe.py {51001..51008}
for i in 0 1
do
  python -B run.py "$i"
  python -B confirm.py "$i"
  python -B fork.py "$i"
done
python -B verify.py
```

若有意修改实验协议，在新目录下用 `python -B confirm.py plan` 生成自己的 frozen.json。哈希使用原始字节，需保持源码和协议文件换行。正式训练脚本会跳过已有同名结果，请用空目录复现。

## 最小调用

```python
from run import run
from metrics import stats
for mode in ["prev", "up_high", "down_rise"]:
    result = run(55001, mode)
    print(mode, stats(result))
```

模型的调用路径为 stream.Model → stream.stack → stream.Reader。训练时传入与模型同设备的标量张量 delta = α−1。未干预、推理或测量普通导数时传入 None。控制器每四次更新前由 `probe(m, batch[::2], False)` 读取训练批的一致性。需开启 autograd，用普通梯度测量，勿在反向前更改 delta。控制器的慢均值属于训练状态，恢复中断训练时需要一起恢复。当前实现面向四层、八分支的实验模型，其他深度需相应修改 probe 中的配对索引和平均分母。
