from datetime import datetime
from time import perf_counter

from matplotlib import font_manager
from matplotlib.pyplot import plot as mplot, rcParams, savefig, subplots, legend, tight_layout
from numpy import abs as nabs, arange, ndarray, sqrt
from torch import Tensor, cuda, from_numpy, manual_seed, no_grad
from torch.nn import Module

from data import AirlinePassengers
from models import LSTMModel, RNNModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"姓名：黄应辉  学号：2024611031  专业：计算机科学与技术  {datetime.now():%Y-%m-%d %H:%M}")
    data: AirlinePassengers = AirlinePassengers()
    models: dict[str, Module] = {
        "RNN": RNNModel(hidden_size=32, num_layers=2),
        "LSTM": LSTMModel(hidden_size=32, num_layers=2),
    }
    trainers: dict[str, Trainer] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    naive: float = data.baseline_rmse("test") * data.std
    rows: list[tuple[str, int, float, float, float, float]] = []
    for name, model in models.items():
        trainer: Trainer = Trainer(model, device="cuda", lr=1e-2, checkpoint=f"data/checkpoint_{name}.pt")
        warm_x: ndarray
        warm_y: ndarray
        warm_x, warm_y = data.sample_all("train")
        _ = trainer.train_step(warm_x, warm_y)
        started: float = perf_counter()
        trainer.fit(data)
        elapsed: float = perf_counter() - started
        trainer.load()
        trainers[name] = trainer
        histories[name] = trainer.history
        x: ndarray
        y: ndarray
        x, y = data.sample_all("test")
        inputs: Tensor = from_numpy(x).to("cuda")
        with no_grad():
            pred: ndarray = model(inputs).squeeze(-1).cpu().numpy() + x[:, -1, 0]
        truth: ndarray = y + x[:, -1, 0]
        rmse: float = float(sqrt(((pred - truth) ** 2).mean())) * data.std
        mae: float = float(nabs(pred - truth).mean()) * data.std
        params: int = sum(p.numel() for p in model.parameters())
        rows.append((name, params, elapsed, rmse, mae, trainer.best))
        print(f"[{name}] 参数 {params}  训练 {elapsed:.1f}s  test RMSE {rmse:.1f} 人  MAE {mae:.1f} 人  best dev {trainer.best:.1f} 人")
    print(f"朴素基线 test RMSE {naive:.1f} 人")
    for name, params, elapsed, rmse, mae, dev in rows:
        verdict: str = "赢基线" if rmse < naive else "未赢基线"
        print(f"[{name}] 判定: {verdict} (差距 {rmse - naive:+.1f} 人)")
    for font in font_manager.fontManager.ttflist:
        if "Noto Sans CJK SC" in font.name:
            rcParams["font.family"] = "Noto Sans CJK SC"
            break
    rcParams["axes.unicode_minus"] = False
    figure, axis = subplots(figsize=(9, 4.5))
    for name, history in histories.items():
        steps: ndarray = arange(1, len(history["train"]) + 1)
        eval_steps: ndarray = arange(5, 5 * (len(history["dev"]) + 1), 5)[: len(history["dev"])]
        color: str = "tab:blue" if name == "RNN" else "tab:red"
        mplot(steps, history["train"], "-", color=color, alpha=0.35, label=f"{name} train")
        mplot(eval_steps, history["dev"], "o-", ms=4, color=color, label=f"{name} dev")
    axis.axhline(naive / data.std, color="gray", ls="--", lw=1, label="朴素基线")
    axis.set_xlabel("epoch")
    axis.set_ylabel("RMSE（标准化）")
    axis.set_title("RNN vs LSTM：训练损失曲线（细线 train，粗点线 dev，全同设置）")
    axis.legend()
    tight_layout()
    savefig("docs/assets/loss_rnn_vs_lstm.png", dpi=150)
    print("损失曲线已保存 docs/assets/loss_rnn_vs_lstm.png")
