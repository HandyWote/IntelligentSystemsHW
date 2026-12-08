from json import dump
from pathlib import Path
from sys import path as sys_path
from time import perf_counter
from typing import cast, override

sys_path.insert(0, "src")

from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.pyplot import rcParams, savefig, subplots, tight_layout
from numpy import abs as nabs
from numpy import arange, ndarray, sqrt
from torch import Tensor, cuda, from_numpy, manual_seed, no_grad
from torch.nn import LSTM, Linear, Module

from data import AirlinePassengers
from models import LSTMModel
from trainer import Trainer


class AttnLSTMModel(Module):
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 32,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.lstm: LSTM = LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.score: Linear = Linear(hidden_size, 1)
        self.head: Linear = Linear(hidden_size, output_size)
        self.last_weights: Tensor = Tensor(0)

    @override
    def forward(self, x: Tensor) -> Tensor:
        out: Tensor
        _: Tensor
        out, _ = self.lstm(x)
        weights: Tensor = out.softmax(dim=1)
        pooled: Tensor = (out * weights).sum(dim=1)
        self.last_weights = weights.detach()
        return self.head(pooled)


if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    data: AirlinePassengers = AirlinePassengers()
    naive: float = data.baseline_rmse("test") * data.std
    histories: dict[str, dict[str, list[float]]] = {}
    results: list[dict[str, str | int | float]] = []
    weights_all: ndarray = ndarray(0)
    configs: dict[str, Module] = {
        "LSTM": LSTMModel(hidden_size=32, num_layers=2),
        "LSTM+Attn": AttnLSTMModel(hidden_size=32, num_layers=2),
    }
    for name, model in configs.items():
        trainer: Trainer = Trainer(model, device="cuda", lr=1e-2, checkpoint=f"data/checkpoint_{name.replace('+', '')}.pt")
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
            if name == "LSTM+Attn":
                attn: AttnLSTMModel = cast(AttnLSTMModel, model)
                weights_all = attn.last_weights.cpu().numpy()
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
    output_path: Path = Path("data/attn_compare.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        dump({"naive_baseline": round(naive, 2), "results": results}, handle, ensure_ascii=False, indent=2)
    print(f"数字已保存 {output_path}")
    for font in font_manager.fontManager.ttflist:
        if "Noto Sans CJK SC" in font.name:
            rcParams["font.family"] = "Noto Sans CJK SC"
            break
    rcParams["axes.unicode_minus"] = False
    figure: Figure
    axes: list[Axes]
    figure, axes = subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].set_title("训练损失曲线")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("RMSE（标准化）")
    colors: dict[str, str] = {"LSTM": "tab:red", "LSTM+Attn": "tab:orange"}
    for name, history in histories.items():
        steps: ndarray = arange(1, len(history["train"]) + 1)
        eval_steps: ndarray = arange(5, 5 * (len(history["dev"]) + 1), 5)[: len(history["dev"])]
        color: str = colors[name]
        axes[0].plot(steps, history["train"], "-", color=color, alpha=0.35, label=f"{name} train")
        axes[0].plot(eval_steps, history["dev"], "o-", ms=4, color=color, label=f"{name} dev")
    axes[0].axhline(naive / data.std, color="gray", ls="--", lw=1, label="朴素基线")
    axes[0].legend()
    labels: list[str] = []
    x_test: ndarray
    y_test: ndarray
    x_test, y_test = data.sample_all("test")
    months: ndarray = arange(144)
    for row in range(x_test.shape[0]):
        last_month: int = int(months[months.shape[0] - x_test.shape[0] + row])
        labels.append(f"{1949 + last_month // 12}年{last_month % 12 + 1}月起")
    for idx in range(x_test.shape[0]):
        axes[1].plot(
            arange(1, 13),
            weights_all[idx, :, 0],
            "o-",
            ms=4,
            label=f"窗口 {idx + 1}（{labels[idx]}）",
        )
    axes[1].set_title("注意力权重：12 个输入月份的贡献")
    axes[1].set_xlabel("窗口内月份位置（1=最早，12=最近月）")
    axes[1].set_ylabel("注意力权重")
    axes[1].set_xticks(arange(1, 13))
    axes[1].legend()
    tight_layout()
    savefig("docs/assets/attn_weights.png", dpi=150)
    print("注意力可视化已保存 docs/assets/attn_weights.png")
