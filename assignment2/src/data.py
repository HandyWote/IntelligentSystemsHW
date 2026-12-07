# 引入 Path 以面向对象方式管理文件路径，跨平台不必操心分隔符
from pathlib import Path
# HTTPMessage 只是 urlretrieve 返回值里的响应头类型，为类型标注而引入
from http.client import HTTPMessage
# urlretrieve 负责首次运行时把远程 CSV 下载到本地缓存
from urllib.request import urlretrieve

# 只从 numpy 引入实际用到的函数与类型，避免整库导入
from numpy import arange, cos, float32, full, ndarray, pi, sin, sqrt, stack
# cast 用于在类型检查器面前做显式且诚实的类型收窄
from typing import cast
# default_rng 生成可控随机流，保证每次运行的抽样完全可复现
from numpy.random import Generator, default_rng
# read_csv 读入原始表格，DataFrame 承载并导出各切分段
from pandas import DataFrame, read_csv

# 数据源：GitHub 上的经典"国际航空乘客"月度时序（1949-1960，共 144 条）
DATA_URL: str = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
# 随机种子取学号后四位 1031，保证抽样结果可复现
SEED: int = 1031


# 数据集类：负责下载缓存、标准化、按时间切分与滑窗采样
class AirlinePassengers:
    # 构造时一次性完成下载、标准化统计与三段切分
    # 参数 window=12：滑窗覆盖 12 个月，正好一个完整年周期
    # 参数 horizon=1：用过去一年预测下一个月
    def __init__(self, data_dir: str = "data", window: int = 12, horizon: int = 1) -> None:
        # 记录缓存目录位置
        self.data_dir: Path = Path(data_dir)
        # 目录不存在就创建（含父目录），已存在则静默通过
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # 原始 CSV 的本地缓存路径
        self.csv_path: Path = self.data_dir / "airline-passengers.csv"
        # 只在本地没有缓存时才联网下载
        if not self.csv_path.exists():
            # 下载并写盘；返回值对本流程无用
            downloaded: tuple[str, HTTPMessage] = urlretrieve(DATA_URL, self.csv_path)
            # 显式接住再丢弃返回值，避免"未使用"告警
            _ = downloaded
        # 读入整张表：第 0 列是月份字符串，第 1 列是乘客数
        self.df: DataFrame = read_csv(self.csv_path)
        # 按位置取第 2 列（乘客数）转成 float32 一维数组，不依赖列名
        raw: ndarray = cast(ndarray, self.df.iloc[:, 1].to_numpy(dtype=float32))
        # 保留原始序列，供自检与统计使用
        self.series: ndarray = raw
        # 记录滑窗长度
        self.window: int = window
        # 记录预测步长
        self.horizon: int = horizon
        # 序列总条数（应为 144）
        count: int = len(raw)
        # 按时间先后 7:2:1 切分；时序数据必须按顺序切，打乱会造成未来信息泄漏
        self.bounds: dict[str, tuple[int, int]] = {
            # 训练段：前 70%
            "train": (0, int(count * 0.7)),
            # 验证段：中间 20%，用于选模型与早停
            "dev": (int(count * 0.7), int(count * 0.9)),
            # 测试段：最后 10%，只在最终评估时碰
            "test": (int(count * 0.9), count),
        }
        # 训练段起点下标
        low: int = self.bounds["train"][0]
        # 训练段终点下标
        high: int = self.bounds["train"][1]
        # 标准化均值只用训练段估计，防止验证/测试信息泄漏进预处理
        self.mean: float = float(raw[low:high].mean())
        # 标准差同样只取训练段，与均值构成统一的"尺子"
        self.std: float = float(raw[low:high].std())
        # 各切分段的标签序列与特征矩阵都存放在这里
        self.parts: dict[str, dict[str, ndarray]] = {}
        # 每条样本在一年中的月序号 0..11，用于构造周期特征
        month: ndarray = arange(count) % 12
        # 三通道特征沿新维度拼成 (144, 3) 的特征矩阵
        feats: ndarray = stack(
            [
                # 通道 1：标准化后的乘客数，模型的主要输入
                (raw - self.mean) / self.std,
                # 通道 2：月序正弦编码，把月份周期显式喂给网络
                (sin(2 * pi * month / 12)).astype(float32),
                # 通道 3：月序余弦编码，与 sin 搭配才能无歧义定位月份
                (cos(2 * pi * month / 12)).astype(float32),
            ],
            # 沿新增的第 1 轴堆叠，得到 (样本数, 特征数)
            axis=1,
        ).astype(float32)
        # 逐段导出 CSV 并准备标签与特征
        for name, (low, high) in self.bounds.items():
            # 该段的原始乘客数
            segment: ndarray = raw[low:high]
            # 该段原始表格（月份+人数），重置索引便于单独阅读
            frame: DataFrame = self.df.iloc[low:high].reset_index(drop=True)
            # 每段另存一份 CSV，方便人工核对切分结果
            frame.to_csv(self.data_dir / f"{name}.csv", index=False)
            # 标签序列用训练段统计量标准化（三段同一把尺子），特征取对应切片
            self.parts[name] = {"values": ((segment - self.mean) / self.std).astype(float32), "feats": feats[low:high]}
        # 每个切分配一个种子不同的随机发生器：训练抽样随机但可复现
        self.rngs: dict[str, Generator] = {name: default_rng(SEED + index) for index, name in enumerate(self.bounds)}

    # 随机起点采样：训练时用，每次取 batch_size 个随机窗口
    def sample(self, split: str, batch_size: int, window: int | None = None) -> tuple[ndarray, ndarray]:
        # 允许临时指定窗口长度，默认用构造时的值
        length: int = window if window else self.window
        # 该段标准化后的标签序列
        values: ndarray = self.parts[split]["values"]
        # 该段三通道特征
        feats: ndarray = self.parts[split]["feats"]
        # 为每个样本抽一个随机窗口起点，上界保证窗口与标签都不越界
        starts: ndarray = self.rngs[split].integers(0, len(values) - length - self.horizon + 1, size=batch_size)
        # 起点列 + 0..length-1 行广播成 (batch, window) 下标矩阵
        index: ndarray = starts[:, None] + arange(length)[None, :]
        # 按下标取出 (batch, window, 3) 的输入
        x: ndarray = feats[index]
        # 目标：窗口末尾再往后第 horizon 步的标准化人数
        target: ndarray = values[starts + length + self.horizon - 1]
        # 标签 = 后月减前月（标准化月增量）；学"变化量"比学绝对水平容易得多
        y: ndarray = target - values[starts + length + self.horizon - 2]
        # 返回 float32 输入与一维标签
        return x.astype(float32), y.astype(float32)

    # 全量滑窗采样：穷举该段所有合法窗口，评估与全批训练用
    def sample_all(self, split: str, window: int | None = None) -> tuple[ndarray, ndarray]:
        # 允许临时指定窗口长度，默认用构造值
        length: int = window if window else self.window
        # 该段标准化后的标签序列
        values: ndarray = self.parts[split]["values"]
        # 该段三通道特征
        feats: ndarray = self.parts[split]["feats"]
        # 起点 0..N-1 全部枚举，不做随机抽样，评估指标因此稳定
        starts: ndarray = arange(0, len(values) - length - self.horizon + 1)
        # 与 sample 相同：广播出每个窗口的连续下标矩阵
        index: ndarray = starts[:, None] + arange(length)[None, :]
        # 取出全部窗口的输入
        x: ndarray = feats[index]
        # 每个窗口后第 horizon 步的标准化人数
        target: ndarray = values[starts + length + self.horizon - 1]
        # 标签同样是"后月减前月"的标准化增量
        y: ndarray = target - values[starts + length + self.horizon - 2]
        # 返回 float32 输入与标签
        return x.astype(float32), y.astype(float32)

    # 朴素基线：直接拿 horizon 步前的值当预测，衡量"用上月复制本月"的误差
    def baseline_rmse(self, split: str, window: int | None = None) -> float:
        # 窗口长度，默认取构造值
        length: int = window if window else self.window
        # 该段标准化后的标签序列
        values: ndarray = self.parts[split]["values"]
        # 真实目标：与各预测位置逐一对齐的未来值
        targets: ndarray = values[length : len(values) - self.horizon + 1]
        # 预测值：目标位置往前挪 horizon 步的历史值（即"上个月的值"）
        guesses: ndarray = values[length - self.horizon : len(values) - self.horizon]
        # 在标准化尺度上计算均方根误差
        rmse: ndarray = sqrt(((guesses - targets) ** 2).mean())
        # 转回 Python float 返回
        return float(rmse)


# 直接运行本文件时执行数据自检
if __name__ == "__main__":
    # 构造数据集（本地无缓存时自动下载）
    data: AirlinePassengers = AirlinePassengers()
    # 打印总条数与三段长度，肉眼核对切分
    print("总条数", len(data.series), "切分", {name: (int(hi) - int(lo)) for name, (lo, hi) in data.bounds.items()})
    # 断言经典数据集固定 144 个月度点，防止下载不完整
    assert len(data.series) == 144, "航空乘客数据应为 144 个月度点"
    # 断言乘客数为正数，防止读错列或数据损坏
    assert float(data.series.min()) > 0.0, "乘客人数必须为正数"
    # 对三个切分段逐一做形状自检
    for split in ["train", "dev", "test"]:
        # 每段随机抽 64 个窗口样本
        x, y = data.sample(split, 64)
        # 输入形状应为 (64, 12, 3)：批大小 × 窗口长度 × 特征通道
        assert x.shape == (64, data.window, 3), f"{split} 输入形状异常: {x.shape}"
        # 标签应为长度 64 的一维数组
        assert y.shape == (64,), f"{split} 标签形状异常: {y.shape}"
    # 另抽一条训练样本做可读性展示
    x, y = data.sample("train", 1)
    # 说明接下来打印的窗口内容
    print("一条窗口输入[乘客数, sin(月), cos(月)](标准化):")
    # 打印通道 1：窗口内 12 个月的标准化乘客数
    print("  乘客数:", [round(float(v), 3) for v in x[0, :, 0]])
    # 打印通道 2：月序正弦编码
    print("  sin:", [round(float(v), 2) for v in x[0, :, 1]])
    # 打印通道 3：月序余弦编码
    print("  cos:", [round(float(v), 2) for v in x[0, :, 2]])
    # 打印标签：标准化月增量，以及按 std 还原出的真实人数增量
    print("对应标签(标准化月增量):", round(float(y[0]), 3), "还原为人数:", round(float(y[0]) * data.std, 1))
    # 打印朴素基线在测试段的 RMSE（标准化尺度），供与模型对照
    print("朴素基线 test RMSE(标准化):", round(data.baseline_rmse("test"), 4))
    # 全部断言通过后的收尾提示
    print("自检通过：条数、形状、数值范围均正常")
