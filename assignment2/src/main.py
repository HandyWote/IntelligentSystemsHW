# datetime 用于在输出首行打印当前日期时间
from datetime import datetime
# perf_counter 提供高精度计时，统计各模型训练耗时
from time import perf_counter

# font_manager 用来扫描系统字体，找可用的中文字体
from matplotlib import font_manager
# 绘图函数统一加 m 前缀避免与变量名冲突；rcParams 设全局样式
from matplotlib.pyplot import plot as mplot, rcParams, savefig, subplots, legend, tight_layout
# nabs 逐元素取绝对值算 MAE；ndarray 做类型标注
from numpy import abs as nabs, arange, ndarray, sqrt
# torch 核心符号：张量、CUDA 检测、numpy 互转、固定种子、无梯度上下文
from torch import Tensor, cuda, from_numpy, manual_seed, no_grad
# Module 仅用于字典的类型标注
from torch.nn import Module

# 三大本地模块：数据、模型、训练器
from data import AirlinePassengers
from models import LSTMModel, RNNModel
from trainer import Trainer

# 脚本入口：固定种子 → 建数据 → 训练 RNN 与 LSTM → 汇总评估 → 画曲线
if __name__ == "__main__":
    # 固定全局随机种子，保证权重初始化等可复现
    manual_seed(1031)
    # 固定 GPU 全部设备的随机种子，多卡环境下同样可复现
    cuda.manual_seed_all(1031)
    # 作业要求的首行：姓名学号与当前时间
    print(f"姓名：黄应辉  学号：2024611031  专业：计算机科学与技术  {datetime.now():%Y-%m-%d %H:%M}")
    # 构造数据集（含下载缓存、标准化统计与三段切分）
    data: AirlinePassengers = AirlinePassengers()
    # 待对比的模型字典：RNN 与 LSTM 用完全相同的超参数
    models: dict[str, Module] = {
        # RNN：隐层 32、两层堆叠
        "RNN": RNNModel(hidden_size=32, num_layers=2),
        # LSTM：隐层 32、两层堆叠，与 RNN 对齐以便公平比较
        "LSTM": LSTMModel(hidden_size=32, num_layers=2),
    }
    # 汇总各模型的训练器
    trainers: dict[str, Trainer] = {}
    # 汇总各模型的损失曲线
    histories: dict[str, dict[str, list[float]]] = {}
    # 朴素基线：标准化 RMSE × std，换算成"人数"单位
    naive: float = data.baseline_rmse("test") * data.std
    # 汇总表：每行 (模型名, 参数量, 训练秒数, RMSE, MAE, best dev)
    rows: list[tuple[str, int, float, float, float, float]] = []
    # 逐个模型完成训练与评估
    for name, model in models.items():
        # 建训练器：GPU、lr=0.01，检查点按模型名分文件，避免互相覆盖
        trainer: Trainer = Trainer(model, device="cuda", lr=1e-2, checkpoint=f"data/checkpoint_{name}.pt")
        # 预热样本声明
        warm_x: ndarray
        warm_y: ndarray
        # 取全部训练窗口做一次预跑
        warm_x, warm_y = data.sample_all("train")
        # 预热一步：提前把 GPU 内核、显存分配等一次性开销消化掉
        _ = trainer.train_step(warm_x, warm_y)
        # 记录训练开始时刻
        started: float = perf_counter()
        # 完整训练：全批更新 + 定期 dev 评估 + 存最优 + 早停
        trainer.fit(data)
        # 计算纯训练耗时（不含预热）
        elapsed: float = perf_counter() - started
        # 回载 dev 最优时刻的检查点，避免用过拟合的末轮权重做评估
        trainer.load()
        # 登记训练器
        trainers[name] = trainer
        # 登记曲线数据
        histories[name] = trainer.history
        # 评估样本声明
        x: ndarray
        y: ndarray
        # 穷举测试段全部窗口
        x, y = data.sample_all("test")
        # 输入上 GPU
        inputs: Tensor = from_numpy(x).to("cuda")
        # 无梯度推理，节省显存与时间
        with no_grad():
            # 输出是标准化增量，加回"上月值"x[:, -1, 0] 还原为水平人数
            pred: ndarray = model(inputs).squeeze(-1).cpu().numpy() + x[:, -1, 0]
        # 真实值同样由"标签增量 + 上月值"还原
        truth: ndarray = y + x[:, -1, 0]
        # RMSE：均方误差开方后乘 std，还原为"人数"单位
        rmse: float = float(sqrt(((pred - truth) ** 2).mean())) * data.std
        # MAE：平均绝对误差同样按 std 还原为"人数"单位
        mae: float = float(nabs(pred - truth).mean()) * data.std
        # 统计可训练参数总量，衡量模型规模
        params: int = sum(p.numel() for p in model.parameters())
        # 登记该模型一行结果
        rows.append((name, params, elapsed, rmse, mae, trainer.best))
        # 打印该模型的关键指标
        print(f"[{name}] 参数 {params}  训练 {elapsed:.1f}s  test RMSE {rmse:.1f} 人  MAE {mae:.1f} 人  best dev {trainer.best:.1f} 人")
    # 训练评估全部结束后打印朴素基线 RMSE（人数单位）
    print(f"朴素基线 test RMSE {naive:.1f} 人")
    # 逐模型给出与基线的高下判定
    for name, params, elapsed, rmse, mae, dev in rows:
        # 模型 RMSE 低于基线才算"赢基线"
        verdict: str = "赢基线" if rmse < naive else "未赢基线"
        # 打印判定与差距（带正负号）
        print(f"[{name}] 判定: {verdict} (差距 {rmse - naive:+.1f} 人)")
    # 扫描系统字体，寻找 Noto Sans CJK SC 以支持图中中文
    for font in font_manager.fontManager.ttflist:
        # 找到就设为全局字体并停止搜索
        if "Noto Sans CJK SC" in font.name:
            # 设定全局字体族
            rcParams["font.family"] = "Noto Sans CJK SC"
            # 拿到第一个匹配即可
            break
    # 修正负号显示：部分字体缺 U+2212，禁用其自动替换
    rcParams["axes.unicode_minus"] = False
    # 新建 9×4.5 英寸画布，返回图与坐标轴
    figure, axis = subplots(figsize=(9, 4.5))
    # 逐模型绘制训练/验证曲线
    for name, history in histories.items():
        # x 轴：epoch 序号 1..N
        steps: ndarray = arange(1, len(history["train"]) + 1)
        # dev 曲线的 x 坐标：每 5 轮一个点，截到实际点数
        eval_steps: ndarray = arange(5, 5 * (len(history["dev"]) + 1), 5)[: len(history["dev"])]
        # 两模型同图配色：RNN 蓝系、LSTM 红系
        color: str = "tab:blue" if name == "RNN" else "tab:red"
        # 训练曲线：细半透明线，避免喧宾夺主
        mplot(steps, history["train"], "-", color=color, alpha=0.35, label=f"{name} train")
        # dev 曲线：带圆点标记的实线，每 5 轮一个点
        mplot(eval_steps, history["dev"], "o-", ms=4, color=color, label=f"{name} dev")
    # 画朴素基线参考横线（换算回标准化尺度与曲线同轴）
    axis.axhline(naive / data.std, color="gray", ls="--", lw=1, label="朴素基线")
    # x 轴标签
    axis.set_xlabel("epoch")
    # y 轴标签（标准化 RMSE）
    axis.set_ylabel("RMSE（标准化）")
    # 图表标题，说明曲线含义与对比设置
    axis.set_title("RNN vs LSTM：训练损失曲线（细线 train，粗点线 dev，全同设置）")
    # 显示图例
    axis.legend()
    # 自动收紧边距
    tight_layout()
    # 保存曲线图到 docs/assets，150 dpi
    savefig("docs/assets/loss_rnn_vs_lstm.png", dpi=150)
    # 收尾提示：曲线图已写出
    print("损失曲线已保存 docs/assets/loss_rnn_vs_lstm.png")
