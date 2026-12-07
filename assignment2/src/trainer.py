# inf 表示正无穷，用于初始化"历史最优 dev"记录
from math import inf, sqrt
# Path 管理检查点文件路径
from pathlib import Path
# Any 用于标注反序列化出来的任意结构，cast 做类型收窄
from typing import Any, cast

# ndarray 是 numpy 数组类型标注
from numpy import ndarray
# torch 核心符号：张量、numpy 互转、模型存取、无梯度上下文
from torch import Tensor, from_numpy, load, no_grad, save
# Module 基类、MSE 损失
from torch.nn import Module, MSELoss
# Adam 优化器与所有优化器共同的基类
from torch.optim import Adam, Optimizer

# 数据集类，承担采样与统计量换算
from data import AirlinePassengers


# 训练器：把"采样 → 前向 → 反传 → 评估 → 存档"封装成可复用流程
class Trainer:
    # 参数 lr 是学习率，checkpoint 是存档路径
    def __init__(
        self,
        model: Module,
        device: str = "cpu",
        lr: float = 1e-2,
        checkpoint: str = "data/checkpoint.pt",
    ) -> None:
        # 记录计算设备（cpu 或 cuda），张量搬运都要用它
        self.device: str = device
        # 模型整体搬到目标设备上
        self.model: Module = model.to(device)
        # 均方误差损失：与 RMSE 的平方成正比，回归任务标准选择
        self.loss_fn: MSELoss = MSELoss()
        # Adam 自适应优化器，按各参数梯度历史自适应调步长
        self.optimizer: Optimizer = Adam(model.parameters(), lr=lr)
        # 检查点文件路径
        self.checkpoint: Path = Path(checkpoint)
        # 历史最优 dev 误差（人数尺度），初始为正无穷保证第一次必刷新
        self.best: float = inf
        # 曲线数据：train 记每轮损失，dev 每 eval_every 轮记一次
        self.history: dict[str, list[float]] = {"train": [], "dev": []}
        # (epoch, train_loss, dev) 记录表，便于离线分析
        self.records: list[tuple[int, float, float]] = []

    # 单次训练步：全批前向 + 反向传播 + 参数更新，返回本轮 RMSE(标准化)
    def train_step(self, x: ndarray, y: ndarray) -> float:
        # 切到训练模式：启用反向传播等训练期行为
        self.model.train()
        # numpy 输入转张量并搬到训练设备
        inputs: Tensor = from_numpy(x).to(self.device)
        # 标签同样转张量上设备
        labels: Tensor = from_numpy(y).to(self.device)
        # 模型输出 squeeze(-1) 去掉末维，与标签形状对齐后算 MSE
        loss: Tensor = self.loss_fn(self.model(inputs).squeeze(-1), labels)
        # 清掉上一轮残留的梯度，防止累加
        self.optimizer.zero_grad()
        # 反向传播：从损失出发算出所有参数的梯度
        loss.backward()
        # 按梯度走一步 Adam 更新
        self.optimizer.step()
        # 开方即本轮 RMSE（仍是标准化尺度）
        return float(sqrt(loss.item()))

    # 评估指定切分段：返回 RMSE，且已还原为"人数"单位
    def evaluate(self, data: AirlinePassengers, split: str, window: int | None = None) -> float:
        # 切到评估模式：关闭训练期专用行为
        self.model.eval()
        # 穷举该段全部窗口样本
        x, y = data.sample_all(split, window)
        # 输入搬上设备
        inputs: Tensor = from_numpy(x).to(self.device)
        # 标签搬上设备
        labels: Tensor = from_numpy(y).to(self.device)
        # 无梯度上下文：只做推理，省显存又提速
        with no_grad():
            # 推理输出的是标准化增量，加回"上月值"x[:, -1, 0] 还原成水平值
            guess: ndarray = self.model(inputs).squeeze(-1).cpu().numpy() + x[:, -1, 0]
        # 真实值同样由"标签增量 + 上月值"还原到水平尺度
        truth: ndarray = y + x[:, -1, 0]
        # 在标准化尺度上算 RMSE，再乘 std 还原成"人数"单位
        return float(sqrt(((guess - truth) ** 2).mean())) * data.std

    # 保存检查点：模型参数 + 优化器状态 + 当前最优 dev
    def save(self) -> None:
        save(
            # 打包三样东西，恢复训练时缺一不可
            {
                # 模型权重
                "model": self.model.state_dict(),
                # 优化器动量等状态
                "optimizer": self.optimizer.state_dict(),
                # 当时的最优 dev 值
                "best": self.best,
            },
            # 写入检查点文件
            self.checkpoint,
        )

    # 从检查点恢复：权重、优化器状态与最优记录一并载回
    def load(self) -> None:
        # 载入整包内容；文件可信，允许关闭只读权重限制
        state: dict[str, Any] = cast("dict[str, Any]", load(self.checkpoint, weights_only=False))
        # 恢复模型参数
        self.model.load_state_dict(state["model"])
        # 恢复优化器状态
        self.optimizer.load_state_dict(state["optimizer"])
        # 恢复历史最优 dev
        self.best = cast(float, state["best"])

    # 完整训练循环：全批训练 + 周期性 dev 评估 + 存最优 + 早停
    # 参数 epochs 总轮数，eval_every 每几轮评一次，patience 容忍多少轮无改善
    def fit(
        self,
        data: AirlinePassengers,
        epochs: int = 500,
        eval_every: int = 5,
        patience: int = 100,
    ) -> None:
        # 先取标准差，用于把 dev 误差换算成"人数"
        scale: float = data.std
        # "连续多少轮 dev 没有刷新最优"的计数器
        stale: int = 0
        # 逐轮训练
        for epoch in range(epochs):
            # 每轮都用全部训练窗口做一次全批更新（本作业数据量小，可承受）
            x, y = data.sample_all("train")
            # 跑一步训练，拿本轮 RMSE(标准化)
            train_loss: float = self.train_step(x, y)
            # 追加进训练曲线
            self.history["train"].append(train_loss)
            # 每 eval_every 轮才做一次 dev 评估，省时间
            if (epoch + 1) % eval_every == 0:
                # 在 dev 段评估，结果已是"人数"单位
                dev: float = self.evaluate(data, "dev")
                # dev 曲线除以 std 存成标准化尺度，与 train 曲线同轴可比
                self.history["dev"].append(dev / scale)
                # dev 刷新历史最优：存档并清零停滞计数
                if dev < self.best:
                    # 更新最优记录
                    self.best = dev
                    # 立即把当前最优状态写盘
                    self.save()
                    # 重新计数停滞轮数
                    stale = 0
                else:
                    # 没刷新就累加停滞轮数（按 eval_every 步进）
                    stale += eval_every
                # 每次评估都打印一行进度，train 是标准化 RMSE，dev 是人数
                print(f"epoch {epoch + 1} train {train_loss:.4f} dev {dev:.1f} 人 best {self.best:.1f} 人")
                # 追加进记录表
                self.records.append((epoch + 1, train_loss, dev / scale))
                # 停滞轮数达到容忍上限：提前停止，防止过拟合
                if stale >= patience:
                    # 说明早停触发原因
                    print(f"早停：连续 {stale} 轮 dev 无改善")
                    # 跳出训练循环
                    break
