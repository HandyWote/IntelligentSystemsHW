from math import inf, sqrt
from pathlib import Path
from typing import Any, cast

from numpy import ndarray
from torch import Tensor, from_numpy, load, no_grad, save
from torch.nn import Module, MSELoss
from torch.optim import Adam, Optimizer

from data import AirlinePassengers


class Trainer:
    def __init__(
        self,
        model: Module,
        device: str = "cpu",
        lr: float = 1e-2,
        checkpoint: str = "data/checkpoint.pt",
    ) -> None:
        self.device: str = device
        self.model: Module = model.to(device)
        self.loss_fn: MSELoss = MSELoss()
        self.optimizer: Optimizer = Adam(model.parameters(), lr=lr)
        self.checkpoint: Path = Path(checkpoint)
        self.best: float = inf
        self.history: dict[str, list[float]] = {"train": [], "dev": []}
        self.records: list[tuple[int, float, float]] = []

    def train_step(self, x: ndarray, y: ndarray) -> float:
        self.model.train()
        inputs: Tensor = from_numpy(x).to(self.device)
        labels: Tensor = from_numpy(y).to(self.device)
        loss: Tensor = self.loss_fn(self.model(inputs).squeeze(-1), labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(sqrt(loss.item()))

    def evaluate(self, data: AirlinePassengers, split: str, window: int | None = None) -> float:
        self.model.eval()
        x, y = data.sample_all(split, window)
        inputs: Tensor = from_numpy(x).to(self.device)
        labels: Tensor = from_numpy(y).to(self.device)
        with no_grad():
            guess: ndarray = self.model(inputs).squeeze(-1).cpu().numpy() + x[:, -1, 0]
        truth: ndarray = y + x[:, -1, 0]
        return float(sqrt(((guess - truth) ** 2).mean())) * data.std

    def save(self) -> None:
        save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best": self.best,
            },
            self.checkpoint,
        )

    def load(self) -> None:
        state: dict[str, Any] = cast("dict[str, Any]", load(self.checkpoint, weights_only=False))
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.best = cast(float, state["best"])

    def fit(
        self,
        data: AirlinePassengers,
        epochs: int = 500,
        eval_every: int = 5,
        patience: int = 100,
    ) -> None:
        scale: float = data.std
        stale: int = 0
        for epoch in range(epochs):
            x, y = data.sample_all("train")
            train_loss: float = self.train_step(x, y)
            self.history["train"].append(train_loss)
            if (epoch + 1) % eval_every == 0:
                dev: float = self.evaluate(data, "dev")
                self.history["dev"].append(dev / scale)
                if dev < self.best:
                    self.best = dev
                    self.save()
                    stale = 0
                else:
                    stale += eval_every
                print(f"epoch {epoch + 1} train {train_loss:.4f} dev {dev:.1f} 人 best {self.best:.1f} 人")
                self.records.append((epoch + 1, train_loss, dev / scale))
                if stale >= patience:
                    print(f"早停：连续 {stale} 轮 dev 无改善")
                    break
