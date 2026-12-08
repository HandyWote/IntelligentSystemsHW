# 智能系统作业 2 —— 任务①：用 RNN / LSTM 预测航空乘客月度人数

用过去 12 个月的乘客数预测下一个月的乘客数（144 个月度点，Box & Jenkins 经典数据集）。
PyTorch 全批量训练，随机种子固定 1031（学号后四位），数据按 7:2:1 按时间顺序切分。

## 环境

- Python 3.12；依赖见 `requirements.txt`：`pip install -r requirements.txt`
- 测试环境：AMD RX 6750 GRE（ROCm 7.1）+ PyTorch 2.13.0+rocm7.1；CPU 也能跑，单次训练约 1 秒
- 数据首次运行时自动下载到 `./data/`（约 2KB），无需手动准备

## 复现步骤（解压后在代码根目录）

```bash
uv sync                     # 安装依赖（pip 用户：pip install -r requirements.txt）
# AMD 显卡（ROCm）需先 export HSA_OVERRIDE_GFX_VERSION=10.3.0；CPU 或 NVIDIA 环境无需
# 主实验：RNN vs LSTM 全同设置对比（表格+双损失曲线），输出 test RMSE/MAE 与朴素基线对比
uv run src/main.py
# 数据自检
uv run src/data.py
```

## 结果概要

| 模型 | 参数量 | test RMSE | test MAE | 判定 |
|---|---|---|---|---|
| 朴素基线（抄上月） | — | 54.8 人 | — | — |
| RNN (h32, L2) | 3,329 | 37.7 人 | 30.4 人 | 赢基线 |
| GRU (h32, L2) | 9,921 | 18.2 人 | 15.3 人 | 赢基线 |
| **LSTM (h32, L2)** | **13,217** | **16.8 人** | **14.3 人** | **赢基线** |

关键设计：输入 = [标准化乘客数, sin(月), cos(月)] 3 通道（循环位置编码）；
预测目标 = 标准化月增量（差分），推理时加回上月值还原——消除趋势外推问题
（Box–Jenkins 差分平稳化 + 有界激活外推受限，详见报告）。

## 加分实验（scripts/，同种子 1031 可复现）

```bash
uv run scripts/ablation_hidden.py    # 隐藏层 16/32/64/128 消融：h=32 最优 (test 17.0 人)
uv run scripts/gru_compare.py        # RNN/GRU/LSTM 三方对比 (37.7/18.2/16.8 人)
uv run scripts/log_compare.py        # log+差分 11.4 人 胜 纯差分 16.8 人
uv run scripts/bilstm_compare.py     # 双向 LSTM 34.7 人 次于单向 20.9 人（同 RNG 流对照）
uv run scripts/attn_compare.py       # 注意力池化 16.9 人 胜取末时刻 20.9 人 + 权重可视化
```

隐藏层消融呈现容量权衡：h=128 dev 最低 (16.7 人) 但 test 泛化不动 (21.0 人)，
89 个训练窗口撑不起 20 万参数；log 对照与经典 airline 模型（先对数再差分）设计一致，
log 管线在各自标准化口径下 dev 误差 0.110 vs 0.239；
双向 LSTM 输入窗口全为过去月份不构成泄漏，但 34625 参数在 89 窗口下反向支路过拟合；
注意力池化仅增 33 个参数（13250 总参数）即压过取末时刻，且权重峰值落在窗口内
第 3--4 月（春季爬坡期）而非最近月，与季节模式一致。

最终权重训练后保存在 `data/checkpoint_LSTM.pt` / `data/checkpoint_RNN.pt`。
