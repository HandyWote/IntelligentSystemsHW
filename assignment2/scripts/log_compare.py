from json import dump
from math import inf, sqrt
from pathlib import Path

from numpy import abs as nabs
from numpy import arange, cos, exp as nexp, float32, float64, log as nlog, ndarray, pi, sin, stack
from pandas import DataFrame, read_csv
from torch import Tensor, cuda, from_numpy, manual_seed, no_grad
from torch.nn import LSTM, RNN, Linear, Module, MSELoss
from torch.optim import Adam, Optimizer

SEED: int = 1031
WINDOW: int = 12
HORIZON: int = 1
EPOCHS: int = 500
EVAL_EVERY: int = 5
PATIENCE: int = 100
LR: float = 1e-2
HIDDEN: int = 32
LAYERS: int = 2
OUT_PATH: Path = Path("data/log_compare.json")
PIPELINES: dict[str, str] = {
    "A_std": "标准化乘客数→月增量目标",
    "B_log": "log乘客数→训练段mean/std标准化→月增量目标",
}


class Line:
    def __init__(self, name: str, series: ndarray, bounds: dict[str, tuple[int, int]], mean: float, std: float) -> None:
        self.name: str = name
        self.mean: float = mean
        self.std: float = std
        self.use_log: bool = name == "B_log"
        month: ndarray = arange(len(series)) % 12
        feats: ndarray = stack(
            [
                ((series - mean) / std).astype(float32),
                sin(2 * pi * month / 12).astype(float32),
                cos(2 * pi * month / 12).astype(float32),
            ],
            axis=1,
        )
        self.parts: dict[str, tuple[ndarray, ndarray]] = {}
        for split, (low, high) in bounds.items():
            self.parts[split] = (feats[low:high], series[low:high])

    def windows(self, split: str) -> tuple[ndarray, ndarray, ndarray]:
        feats: ndarray
        series: ndarray
        feats, series = self.parts[split]
        starts: ndarray = arange(0, len(feats) - WINDOW - HORIZON + 1)
        index: ndarray = starts[:, None] + arange(WINDOW)[None, :]
        x: ndarray = feats[index].astype(float32)
        delta: ndarray = feats[starts + WINDOW + HORIZON - 1, 0] - feats[starts + WINDOW + HORIZON - 2, 0]
        y: ndarray = delta.astype(float32)
        truth: ndarray = series[starts + WINDOW + HORIZON - 1]
        return x, y, truth


class Net(Module):
    def __init__(self, input_size: int = 3, hidden_size: int = HIDDEN, num_layers: int = LAYERS) -> None:
        super().__init__()
        self.lstm: LSTM = LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head: Linear = Linear(hidden_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor
        _: tuple[Tensor, Tensor]
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def forecast(line: Line, model: Module, device: str, split: str) -> tuple[ndarray, ndarray]:
    model.eval()
    x: ndarray
    truth: ndarray
    x, _, truth = line.windows(split)
    with no_grad():
        delta_z: ndarray = model(from_numpy(x).to(device)).squeeze(-1).cpu().numpy()
    z_last: ndarray = x[:, -1, 0]
    z_pred: ndarray = z_last + delta_z
    pred_people: ndarray = (nexp(z_pred * line.std + line.mean) if line.use_log else z_pred * line.std + line.mean).astype(float32)
    truth_people: ndarray = (nexp(truth.astype(float64)) if line.use_log else truth.astype(float64))
    return pred_people, truth_people


def people_metrics(pred: ndarray, truth: ndarray) -> dict[str, float]:
    rmse: float = float(sqrt(((pred - truth) ** 2).mean()))
    mae: float = float(nabs(pred - truth).mean())
    return {"rmse": rmse, "mae": mae}


def train(line: Line, device: str) -> tuple[Module, float, float]:
    warm_rnn: RNN = RNN(input_size=3, hidden_size=HIDDEN, num_layers=LAYERS, batch_first=True)
    warm_head: Linear = Linear(HIDDEN, 1)
    _ = warm_rnn
    _ = warm_head
    model: Module = Net().to(device)
    loss_fn: MSELoss = MSELoss()
    optimizer: Optimizer = Adam(model.parameters(), lr=LR)
    x_train: ndarray
    y_train: ndarray
    x_train, y_train, _ = line.windows("train")
    inputs: Tensor = from_numpy(x_train).to(device)
    labels: Tensor = from_numpy(y_train).to(device)
    x_dev: ndarray
    y_dev: ndarray
    x_dev, y_dev, _ = line.windows("dev")
    dev_inputs: Tensor = from_numpy(x_dev).to(device)
    best_dev_z: float = inf
    best_state: dict[str, Tensor] | None = None
    stale: int = 0
    model.train()
    warm_loss: Tensor = loss_fn(model(inputs).squeeze(-1), labels)
    optimizer.zero_grad()
    warm_loss.backward()
    optimizer.step()
    for epoch in range(EPOCHS):
        model.train()
        loss: Tensor = loss_fn(model(inputs).squeeze(-1), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % EVAL_EVERY == 0:
            model.eval()
            with no_grad():
                pred: ndarray = model(dev_inputs).squeeze(-1).cpu().numpy()
            dev_z: float = float(sqrt(((pred - y_dev) ** 2).mean()))
            if dev_z < best_dev_z:
                best_dev_z = dev_z
                best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
                stale = 0
            else:
                stale += EVAL_EVERY
            if stale >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with no_grad():
        final_pred: ndarray = model(inputs).squeeze(-1).cpu().numpy()
    final_train_z: float = float(sqrt(((final_pred - y_train) ** 2).mean()))
    return model, best_dev_z, final_train_z


def build_raw() -> tuple[ndarray, dict[str, tuple[int, int]]]:
    frame: DataFrame = read_csv(Path("data") / "airline-passengers.csv")
    series: ndarray = frame.iloc[:, 1].to_numpy(dtype=float32)
    count: int = len(series)
    bounds: dict[str, tuple[int, int]] = {
        "train": (0, int(count * 0.7)),
        "dev": (int(count * 0.7), int(count * 0.9)),
        "test": (int(count * 0.9), count),
    }
    return series, bounds


def main() -> None:
    manual_seed(SEED)
    cuda.manual_seed_all(SEED)
    device: str = "cuda"
    series: ndarray
    bounds: dict[str, tuple[int, int]]
    series, bounds = build_raw()
    low: int
    high: int
    low, high = bounds["train"]
    train_raw: ndarray = series[low:high]
    log_series: ndarray = nlog(series.astype(float64))
    log_train: ndarray = log_series[low:high]
    line_a: Line = Line("A_std", series.astype(float64), bounds, float(train_raw.mean()), float(train_raw.std()))
    line_b: Line = Line("B_log", log_series, bounds, float(log_train.mean()), float(log_train.std()))
    lines: dict[str, Line] = {"A_std": line_a, "B_log": line_b}
    lines_data: dict[str, dict[str, float]] = {}
    for key, line in lines.items():
        manual_seed(SEED)
        cuda.manual_seed_all(SEED)
        best_dev_z: float
        final_train_z: float
        model: Module
        model, best_dev_z, final_train_z = train(line, device)
        pred_test: ndarray
        truth_test: ndarray
        pred_test, truth_test = forecast(line, model, device, "test")
        test_metrics: dict[str, float] = people_metrics(pred_test, truth_test)
        pred_dev: ndarray
        truth_dev: ndarray
        pred_dev, truth_dev = forecast(line, model, device, "dev")
        dev_metrics: dict[str, float] = people_metrics(pred_dev, truth_dev)
        lines_data[key] = {
            "pipeline_index": 0.0 if key == "A_std" else 1.0,
            "test_rmse_people": test_metrics["rmse"],
            "test_mae_people": test_metrics["mae"],
            "best_dev_people": dev_metrics["rmse"],
            "best_dev_z": best_dev_z,
            "train_rmse_z": final_train_z,
        }
    a_rmse: float = lines_data["A_std"]["test_rmse_people"]
    b_rmse: float = lines_data["B_log"]["test_rmse_people"]
    winner: str = "B_log" if b_rmse < a_rmse else "A_std"
    payload: dict[str, object] = {
        "seed": SEED,
        "window": WINDOW,
        "epochs": EPOCHS,
        "eval_every": EVAL_EVERY,
        "patience": PATIENCE,
        "lr": LR,
        "model": "LSTM(3->32,2层)+Linear",
        "pipelines": PIPELINES,
        "lines": lines_data,
        "winner": winner,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        dump(payload, handle, ensure_ascii=False, indent=2)
    print("管线            test RMSE(人)  test MAE(人)  best dev(人)  best dev(z)")
    for key, label in [("A_std", "A 线 标准化"), ("B_log", "B 线 log   ")]:
        data: dict[str, float] = lines_data[key]
        rmse_p: float = data["test_rmse_people"]
        mae_p: float = data["test_mae_people"]
        dev_p: float = data["best_dev_people"]
        dev_z: float = data["best_dev_z"]
        print(f"{label}     {rmse_p:>10.1f}     {mae_p:>10.1f}     {dev_p:>10.1f}     {dev_z:>10.4f}")
    print(f"胜者: {winner}  (test RMSE A_std {a_rmse:.1f} 人 vs B_log {b_rmse:.1f} 人)")
    print(f"结果已写入 {OUT_PATH}")


if __name__ == "__main__":
    main()
