from sys import path

path.insert(0, "src")

from json import dump
from pathlib import Path
from time import perf_counter
from typing import TextIO

from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.pyplot import legend, plot as mplot, rcParams, savefig, subplots, tight_layout
from numpy import abs as nabs, arange, ndarray, sqrt
from torch import Tensor, cuda, from_numpy, manual_seed, no_grad

from data import AirlinePassengers
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    data: AirlinePassengers = AirlinePassengers()
    hidden_sizes: list[int] = [16, 32, 64, 128]
    colors: dict[int, str] = {16: "tab:blue", 32: "tab:orange", 64: "tab:green", 128: "tab:red"}
    histories: dict[int, list[float]] = {}
    records: dict[int, dict[str, int | float]] = {}
    naive: float = data.baseline_rmse("test")
    for hidden in hidden_sizes:
        model: LSTMModel = LSTMModel(hidden_size=hidden, num_layers=2)
        trainer: Trainer = Trainer(model, device="cuda", lr=1e-2, checkpoint=f"data/checkpoint_h{hidden}.pt")
        warm_x: ndarray
        warm_y: ndarray
        warm_x, warm_y = data.sample_all("train")
        _ = trainer.train_step(warm_x, warm_y)
        started: float = perf_counter()
        trainer.fit(data, epochs=500, eval_every=5, patience=100)
        elapsed: float = perf_counter() - started
        trainer.load()
        histories[hidden] = trainer.history["dev"]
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
        records[hidden] = {
            "hidden": hidden,
            "params": params,
            "seconds": elapsed,
            "test_rmse": rmse,
            "test_mae": mae,
            "best_dev": trainer.best,
        }
        print(f"[h={hidden}] 参数 {params}  训练 {elapsed:.1f}s  test RMSE {rmse:.1f} 人  MAE {mae:.1f} 人  best dev {trainer.best:.1f} 人")
    print(f"朴素基线 test RMSE {naive:.4f}（标准化）= {naive * data.std:.1f} 人")
    for font in font_manager.fontManager.ttflist:
        if "Noto Sans CJK SC" in font.name:
            rcParams["font.family"] = "Noto Sans CJK SC"
            break
    rcParams["axes.unicode_minus"] = False
    figure: Figure
    axis: Axes
    figure, axis = subplots(figsize=(9, 4.5))
    _ = figure
    for hidden in hidden_sizes:
        dev_curve: list[float] = histories[hidden]
        eval_steps: ndarray = arange(5, 5 * (len(dev_curve) + 1), 5)[: len(dev_curve)]
        mplot(eval_steps, dev_curve, "o-", ms=4, color=colors[hidden], label=f"LSTM h={hidden} dev")
    axis.axhline(naive, color="gray", ls="--", lw=1, label="朴素基线")
    axis.set_xlabel("epoch")
    axis.set_ylabel("RMSE（标准化）")
    axis.set_title("LSTM hidden size 消融：dev RMSE 曲线（h=16/32/64/128，全同设置）")
    legend()
    tight_layout()
    savefig("docs/assets/loss_hidden_ablation.png", dpi=150)
    print("dev 曲线已保存 docs/assets/loss_hidden_ablation.png")
    json_path: Path = Path("data/ablation_hidden.json")
    handle: TextIO = json_path.open("w")
    dump(records, handle, indent=2)
    handle.close()
    print("数字已保存 data/ablation_hidden.json")
