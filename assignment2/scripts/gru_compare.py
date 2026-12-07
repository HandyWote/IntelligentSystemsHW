from json import dump
from pathlib import Path
from sys import path as sys_path
from time import perf_counter
from typing import override

sys_path.insert(0, "src")

from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.pyplot import plot as mplot
from matplotlib.pyplot import rcParams, savefig, subplots, tight_layout
from numpy import abs as nabs
from numpy import arange, ndarray, sqrt
from torch import Tensor, cuda, from_numpy, manual_seed, no_grad
from torch.nn import GRU, Linear, Module

from data import AirlinePassengers
from models import LSTMModel, RNNModel
from trainer import Trainer


class GRUModel(Module):
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 32,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.gru: GRU = GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head: Linear = Linear(hidden_size, output_size)

    @override
    def forward(self, x: Tensor) -> Tensor:
        out: Tensor
        _: Tensor
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    data: AirlinePassengers = AirlinePassengers()
    models: dict[str, Module] = {
        "RNN": RNNModel(hidden_size=32, num_layers=2),
        "LSTM": LSTMModel(hidden_size=32, num_layers=2),
        "GRU": GRUModel(hidden_size=32, num_layers=2),
    }
    order: list[str] = ["RNN", "GRU", "LSTM"]
    histories: dict[str, dict[str, list[float]]] = {}
    naive: float = data.baseline_rmse("test") * data.std
    results: list[dict[str, str | int | float]] = []
    for name in order:
        model: Module = models[name]
        trainer: Trainer = Trainer(model, device="cuda", lr=1e-2, checkpoint=f"data/checkpoint_{name}.pt")
        warm_x: ndarray
        warm_y: ndarray
        warm_x, warm_y = data.sample_all("train")
        _ = trainer.train_step(warm_x, warm_y)
        started: float = perf_counter()
        trainer.fit(data, epochs=500, eval_every=5, patience=100)
        elapsed: float = perf_counter() - started
        trainer.load()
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
        results.append(
            {
                "name": name,
                "params": params,
                "seconds": round(elapsed, 2),
                "test_rmse": round(rmse, 2),
                "test_mae": round(mae, 2),
                "best_dev": round(trainer.best, 2),
            }
        )
        print(
            f"[{name}] 参数 {params}  训练 {elapsed:.1f}s  test RMSE {rmse:.1f} 人  "
            f"MAE {mae:.1f} 人  best dev {trainer.best:.1f} 人"
        )
    print(f"朴素基线 test RMSE {naive:.1f} 人")
    output: Path = Path("data/gru_compare.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        dump({"naive_baseline": round(naive, 2), "results": results}, handle, ensure_ascii=False, indent=2)
    print(f"数字已保存 {output}")
    for font in font_manager.fontManager.ttflist:
        if "Noto Sans CJK SC" in font.name:
            rcParams["font.family"] = "Noto Sans CJK SC"
            break
    rcParams["axes.unicode_minus"] = False
    figure: Figure
    axis: Axes
    figure, axis = subplots(figsize=(9, 4.5))
    colors: dict[str, str] = {"RNN": "tab:blue", "GRU": "tab:green", "LSTM": "tab:red"}
    for name, history in histories.items():
        steps: ndarray = arange(1, len(history["train"]) + 1)
        eval_steps: ndarray = arange(5, 5 * (len(history["dev"]) + 1), 5)[: len(history["dev"])]
        color: str = colors[name]
        mplot(steps, history["train"], "-", color=color, alpha=0.35, label=f"{name} train")
        mplot(eval_steps, history["dev"], "o-", ms=4, color=color, label=f"{name} dev")
    axis.axhline(naive / data.std, color="gray", ls="--", lw=1, label="朴素基线")
    axis.set_xlabel("epoch")
    axis.set_ylabel("RMSE（标准化）")
    axis.set_title("RNN vs GRU vs LSTM：训练损失曲线（细线 train，粗点线 dev，全同设置）")
    axis.legend()
    tight_layout()
    savefig("docs/assets/loss_rnn_gru_lstm.png", dpi=150)
    print("损失曲线已保存 docs/assets/loss_rnn_gru_lstm.png")
