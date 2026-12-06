from pathlib import Path
from http.client import HTTPMessage
from urllib.request import urlretrieve

from numpy import arange, float32, full, ndarray, sqrt
from typing import cast
from numpy.random import Generator, default_rng
from pandas import DataFrame, read_csv

DATA_URL: str = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
SEED: int = 1031


class AirlinePassengers:
    def __init__(self, data_dir: str = "data", window: int = 12, horizon: int = 1) -> None:
        self.data_dir: Path = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path: Path = self.data_dir / "airline-passengers.csv"
        if not self.csv_path.exists():
            downloaded: tuple[str, HTTPMessage] = urlretrieve(DATA_URL, self.csv_path)
            _ = downloaded
        self.df: DataFrame = read_csv(self.csv_path)
        raw: ndarray = cast(ndarray, self.df.iloc[:, 1].to_numpy(dtype=float32))
        self.series: ndarray = raw
        self.window: int = window
        self.horizon: int = horizon
        count: int = len(raw)
        self.bounds: dict[str, tuple[int, int]] = {
            "train": (0, int(count * 0.7)),
            "dev": (int(count * 0.7), int(count * 0.9)),
            "test": (int(count * 0.9), count),
        }
        low: int = self.bounds["train"][0]
        high: int = self.bounds["train"][1]
        self.mean: float = float(raw[low:high].mean())
        self.std: float = float(raw[low:high].std())
        self.parts: dict[str, dict[str, ndarray]] = {}
        for name, (low, high) in self.bounds.items():
            segment: ndarray = raw[low:high]
            frame: DataFrame = self.df.iloc[low:high].reset_index(drop=True)
            frame.to_csv(self.data_dir / f"{name}.csv", index=False)
            self.parts[name] = {"values": ((segment - self.mean) / self.std).astype(float32)}
        self.rngs: dict[str, Generator] = {name: default_rng(SEED + index) for index, name in enumerate(self.bounds)}

    def sample(self, split: str, batch_size: int, window: int | None = None) -> tuple[ndarray, ndarray]:
        length: int = window if window else self.window
        values: ndarray = self.parts[split]["values"]
        starts: ndarray = self.rngs[split].integers(0, len(values) - length - self.horizon + 1, size=batch_size)
        index: ndarray = starts[:, None] + arange(length)[None, :]
        x: ndarray = values[index][:, :, None]
        y: ndarray = values[starts + length + self.horizon - 1]
        return x.astype(float32), y.astype(float32)

    def sample_all(self, split: str, window: int | None = None) -> tuple[ndarray, ndarray]:
        length: int = window if window else self.window
        values: ndarray = self.parts[split]["values"]
        starts: ndarray = arange(0, len(values) - length - self.horizon + 1)
        index: ndarray = starts[:, None] + arange(length)[None, :]
        x: ndarray = values[index][:, :, None]
        y: ndarray = values[starts + length + self.horizon - 1]
        return x.astype(float32), y.astype(float32)

    def baseline_rmse(self, split: str, window: int | None = None) -> float:
        length: int = window if window else self.window
        values: ndarray = self.parts[split]["values"]
        targets: ndarray = values[length : len(values) - self.horizon + 1]
        guesses: ndarray = values[length - self.horizon : len(values) - self.horizon]
        rmse: ndarray = sqrt(((guesses - targets) ** 2).mean())
        return float(rmse)


if __name__ == "__main__":
    data: AirlinePassengers = AirlinePassengers()
    print("总条数", len(data.series), "切分", {name: (int(hi) - int(lo)) for name, (lo, hi) in data.bounds.items()})
    assert len(data.series) == 144, "航空乘客数据应为 144 个月度点"
    assert float(data.series.min()) > 0.0, "乘客人数必须为正数"
    for split in ["train", "dev", "test"]:
        x, y = data.sample(split, 64)
        assert x.shape == (64, data.window, 1), f"{split} 输入形状异常: {x.shape}"
        assert y.shape == (64,), f"{split} 标签形状异常: {y.shape}"
    x, y = data.sample("train", 1)
    print("一条窗口输入(标准化):", [round(float(v), 3) for v in x[0, :, 0]])
    print("对应标签(标准化):", round(float(y[0]), 3), "还原为人数:", round(float(y[0]) * data.std + data.mean, 1))
    print("朴素基线 test RMSE(标准化):", round(data.baseline_rmse("test"), 4))
    print("自检通过：条数、形状、数值范围均正常")
