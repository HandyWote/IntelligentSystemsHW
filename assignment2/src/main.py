from datetime import datetime

from numpy import abs as nabs, ndarray, sqrt
from torch import cuda, from_numpy, manual_seed, no_grad

from data import AirlinePassengers
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"姓名：黄应辉  学号：2024611031  专业：计算机科学与技术  {datetime.now():%Y-%m-%d %H:%M}")
    data: AirlinePassengers = AirlinePassengers()
    model: LSTMModel = LSTMModel(hidden_size=32, num_layers=2)
    trainer: Trainer = Trainer(model, device="cuda", lr=1e-2, checkpoint="data/checkpoint.pt")
    trainer.fit(data)
    trainer.load()
    x, y = data.sample_all("test")
    with no_grad():
        pred_std: ndarray = model(from_numpy(x).to("cuda")).squeeze(-1).cpu().numpy()
    true_std: ndarray = y
    rmse: float = float(sqrt(((pred_std - true_std) ** 2).mean()))
    mae: float = float(nabs(pred_std - true_std).mean())
    naive: float = data.baseline_rmse("test")
    scale: float = data.std
    print(f"test RMSE {rmse:.4f} ({rmse * scale:.1f} 人)  MAE {mae:.4f} ({mae * scale:.1f} 人)  朴素基线 RMSE {naive:.4f} ({naive * scale:.1f} 人)")
    print("达标判定:", "赢基线" if rmse < naive else "未赢基线", f"(差距 {abs(rmse - naive) * scale:.1f} 人)")
