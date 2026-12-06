# 智能系统作业 2 —— 任务①：用 RNN / LSTM 预测航空乘客月度人数

用过去 12 个月的乘客数预测下一个月的乘客数（144 个月度点，Box & Jenkins 经典数据集）。
PyTorch 全批量训练，随机种子固定 1031（学号后四位），数据按 7:2:1 按时间顺序切分。

## 环境

- Python 3.12；依赖见 `requirements.txt`：`pip install -r requirements.txt`
- 测试环境：AMD RX 6750 GRE（ROCm 7.1）+ PyTorch 2.13.0+rocm7.1；CPU 也能跑，单次训练约 30 秒
- 数据首次运行时自动下载到 `./data/`（约 2KB），无需手动准备

## 复现步骤（在 `assignment2/` 目录下）

```bash
uv sync                      # 安装依赖
# 主实验：训练最终模型（LSTM h=32 L=2），输出 test RMSE/MAE 与朴素基线对比
uv run --no-project src/main.py
# 数据自检
uv run --no-project python src/data.py
```

## 结果概要

| 指标 | 数值 |
|---|---|
| test RMSE | 46.5 人（朴素基线 54.8 人，赢基线） |
| test MAE | 39.2 人 |

最终权重训练后保存在 `data/checkpoint.pt`。
