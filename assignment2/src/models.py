# override 装饰器让类型检查器核对 forward 签名与父类 Module 一致
from typing import override

# Tensor 是张量类型标注
from torch import Tensor
# 只引入用到的三个网络层：RNN、LSTM 与全连接层，基类 Module
from torch.nn import LSTM, RNN, Linear, Module


# 基础循环神经网络模型：堆叠简单 RNN 单元 + 线性回归头
class RNNModel(Module):
    # 参数：input_size 每时间步特征数，hidden_size 隐状态维度，
    # num_layers 堆叠层数，output_size 输出维度
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 32,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        # 必须先调用父类构造，Module 的参数注册机制才能生效
        super().__init__()
        # 搭建 2 层简单 RNN，隐状态每步都做"旧记忆×权重 + 新输入×权重 + tanh"
        self.rnn: RNN = RNN(
            # 输入特征通道数（乘客数 + sin + cos）
            input_size=input_size,
            # 隐状态维度：决定记忆容量与参数量
            hidden_size=hidden_size,
            # 堆叠两层，让上层在底层输出上再抽象一次
            num_layers=num_layers,
            # 约定输入形状为 (批, 时间步, 特征)，与 DataLoader 习惯一致
            batch_first=True,
        )
        # 回归头：取最后时刻隐状态，线性映射成对下月的增量预测
        self.head: Linear = Linear(hidden_size, output_size)

    # 前向传播：输入 (批, 12, 3)，输出 (批, 1)
    @override
    def forward(self, x: Tensor) -> Tensor:
        # 先声明类型便于检查器理解解包
        out: Tensor
        # RNN 只返回 (每步隐状态序列, 末步隐状态)，后者这里用不上
        _: Tensor
        # 跑一遍 RNN，得到每个时间步的隐状态序列
        out, _ = self.rnn(x)
        # 只取最后时刻的隐状态 out[:, -1, :]，它已汇总整段窗口信息
        return self.head(out[:, -1, :])


# 长短期记忆网络模型：带门控的 RNN，长依赖能力更强
class LSTMModel(Module):
    # 参数含义与 RNNModel 完全一致，保证两模型公平对比
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 32,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        # 先初始化父类 Module
        super().__init__()
        # PyTorch 的 LSTM 层：内部由四个线性变换（四个门）构成——
        # 遗忘门 f、输入门 i、候选记忆 g、输出门 o，各门都是
        # [W_x·x_t + W_h·h_{t-1} + b] 再过激活；f 决定旧细胞状态保留多少，
        # i 决定新信息写入多少，g 是待写入的候选值，o 决定输出多少；
        # 细胞状态按 c_t = f⊙c_{t-1} + i⊙g 更新，故梯度沿 c 走得更远
        self.lstm: LSTM = LSTM(
            # 输入特征通道数（乘客数 + sin + cos）
            input_size=input_size,
            # 隐状态/细胞状态维度
            hidden_size=hidden_size,
            # 同样堆叠两层，与 RNN 版本对齐
            num_layers=num_layers,
            # 输入形状同为 (批, 时间步, 特征)
            batch_first=True,
        )
        # 同款线性回归头，把末时刻隐状态映成增量预测
        self.head: Linear = Linear(hidden_size, output_size)

    # 前向传播：接口与 RNNModel 完全一致，方便外部无差别调用
    @override
    def forward(self, x: Tensor) -> Tensor:
        # 先声明类型便于检查器理解解包
        out: Tensor
        # LSTM 额外返回 (末时刻隐状态, 末时刻细胞状态) 二元组，这里不使用
        _: tuple[Tensor, Tensor]
        # 跑一遍 LSTM，得到每个时间步的隐状态序列
        out, _ = self.lstm(x)
        # 取最后时刻隐状态交给回归头，输出对下月增量的预测
        return self.head(out[:, -1, :])
