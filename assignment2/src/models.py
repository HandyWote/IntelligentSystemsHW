from typing import override

from torch import Tensor
from torch.nn import LSTM, RNN, Linear, Module


class RNNModel(Module):
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 32,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.rnn: RNN = RNN(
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
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


class LSTMModel(Module):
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
        self.head: Linear = Linear(hidden_size, output_size)

    @override
    def forward(self, x: Tensor) -> Tensor:
        out: Tensor
        _: tuple[Tensor, Tensor]
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])
