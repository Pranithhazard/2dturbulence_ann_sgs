# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %%
import sys, numpy as np, torch
print(sys.executable)
print("NumPy:", np.__version__, "Torch:", torch.__version__)
print("Device:", "cuda" if torch.cuda.is_available()
      else "mps" if torch.backends.mps.is_available() else "cpu")


# %%
from __future__ import annotations
from pathlib import Path

def test_tensorboard(logdir: str = "artifacts/tb_test") -> None:
    """Check TensorBoard version and write a few events."""
    try:
        import tensorboard as tb
        print("TensorBoard:", tb.__version__)
    except Exception as e:
        print("TensorBoard not available:", e)
        print("Tip: pip install tensorboard")
        return

    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as e:
        print("torch.utils.tensorboard missing:", e)
        return

    Path(logdir).mkdir(parents=True, exist_ok=True)
    with SummaryWriter(logdir) as w:
        import numpy as np, torch
        for step in range(5):
            w.add_scalar("demo/random_scalar", float(np.random.rand()), step)
            w.add_histogram("demo/random_hist", torch.randn(256), step)
    print(f"Wrote logs to: {logdir}")

test_tensorboard()


# %%
from __future__ import annotations
import random, numpy as np, torch

def set_seed(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

set_seed(42); DEVICE = get_device()
print("Device:", DEVICE)


# %%
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("../data/raw")

def load_dat(name: str) -> np.ndarray:
    """Read a whitespace-delimited .dat into numpy array."""
    path = RAW / name
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    return df.to_numpy()

# --- Load & combine (sig) ---
train_n4096l_fw16_sig1 = load_dat("upd2_n4096l_fw16_PartialTrainData_sig1.dat")
train_n4096l_fw16_sig2 = load_dat("upd2_n4096l_fw16_PartialTrainData_sig2.dat")
train_n4096l_fw16_sig  = np.concatenate((train_n4096l_fw16_sig1, train_n4096l_fw16_sig2), axis=0)

train_n4096l_fw32_sig1 = load_dat("upd2_n4096l_fw32_PartialTrainData_sig1.dat")
train_n4096l_fw32_sig2 = load_dat("upd2_n4096l_fw32_PartialTrainData_sig2.dat")
train_n4096l_fw32_sig  = np.concatenate((train_n4096l_fw32_sig1, train_n4096l_fw32_sig2), axis=0)

# --- Load (source terms) ---
train_n4096l_fw16_source = load_dat("upd_n4096l_fw16_PartialTrainData_sourceterm.dat")
train_n4096l_fw32_source = load_dat("upd_n4096l_fw32_PartialTrainData_sourceterm.dat")

# --- Derived columns (match original indexing) ---
smag_col_fw16  = np.sqrt(2.0 * (train_n4096l_fw16_sig[:, 18])**2
                         +        train_n4096l_fw16_sig[:, 19]**2
                         +        train_n4096l_fw16_sig[:, 20]**2)
leith_col_fw16 = np.sqrt(train_n4096l_fw16_sig[:, 3]**2 + train_n4096l_fw16_sig[:, 4]**2)

smag_col_fw32  = np.sqrt(2.0 * (train_n4096l_fw32_sig[:, 19])**2
                         +        train_n4096l_fw32_sig[:, 20]**2
                         +        train_n4096l_fw32_sig[:, 21]**2)
leith_col_fw32 = np.sqrt(train_n4096l_fw32_sig[:, 4]**2 + train_n4096l_fw32_sig[:, 5]**2)

# --- Targets/Features (keep original variable names) ---
# fw16
train_n4096l_fw16_sig_model2A_y = train_n4096l_fw16_sig[:, np.r_[0, 1]]
train_n4096l_fw16_sig_model2A_X = train_n4096l_fw16_sig[:, np.r_[3, 4, 8, 9, 10, 11]]

train_n4096l_fw16_sig_model2B_y = train_n4096l_fw16_sig[:, np.r_[0, 1]]
# original commented alt kept; we retain the full 3:18 slice version
train_n4096l_fw16_sig_model2B_X = train_n4096l_fw16_sig[:, 3:18]

# fw32
train_n4096l_fw32_sig_model2A_y = train_n4096l_fw32_sig[:, np.r_[0, 1]]
train_n4096l_fw32_sig_model2A_X = train_n4096l_fw32_sig[:, np.r_[4, 5, 9, 10, 11, 12]]

train_n4096l_fw32_sig_model2B_y = train_n4096l_fw32_sig[:, np.r_[0, 1]]
train_n4096l_fw32_sig_model2B_X = train_n4096l_fw32_sig[:, 4:19]

# source (Model 2B)
train_n4096l_fw16_source_model2B_y = -train_n4096l_fw16_source[:, 0]
train_n4096l_fw16_source_model2B_X =  train_n4096l_fw16_source[:, 1:17]

train_n4096l_fw32_source_model2B_y = -train_n4096l_fw32_source[:, 0]
train_n4096l_fw32_source_model2B_X =  train_n4096l_fw32_source[:, 1:17]

print("Data loaded OK from", RAW)


# %%
print(train_n4096l_fw16_sig.shape, train_n4096l_fw32_sig.shape)
print(train_n4096l_fw16_sig_model2A_X.shape, train_n4096l_fw16_sig_model2A_y.shape)
print(np.isfinite(train_n4096l_fw16_sig).all(), np.isfinite(train_n4096l_fw32_sig).all())


# %%
from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

EPS = 1e-8  # avoid divide-by-zero

def train_val_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.1, seed: int = 42):
    """Shuffle-split X,y into train/val."""
    n = X.shape[0]
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = int(n * val_frac)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]

def fit_standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Columnwise mean/std (float32)."""
    mean = X.mean(axis=0, dtype=np.float64)
    std  = X.std(axis=0, dtype=np.float64)
    std  = np.where(std < EPS, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)

def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize with pre-fit stats."""
    return ((X - mean) / std).astype(np.float32)

class ArrayDataset(Dataset):
    """NumPy → Torch dataset wrapper."""
    def __init__(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = None if y is None else torch.from_numpy(
            y.astype(np.float32).reshape(len(y), -1)
        )
    def __len__(self) -> int: return self.X.shape[0]
    def __getitem__(self, i: int):
        return (self.X[i], self.y[i]) if self.y is not None else self.X[i]

# ---- Example: use fw16 Model 2B for now (repeat for others later) ----
X_all = train_n4096l_fw16_sig_model2B_X
y_all = train_n4096l_fw16_sig_model2B_y

X_tr, y_tr, X_val, y_val = train_val_split(X_all, y_all, val_frac=0.1, seed=42)
xmean, xstd = fit_standardizer(X_tr)
X_tr = apply_standardizer(X_tr, xmean, xstd)
X_val = apply_standardizer(X_val, xmean, xstd)

ds_tr = ArrayDataset(X_tr, y_tr)
ds_val = ArrayDataset(X_val, y_val)

print("train/val sizes:", len(ds_tr), len(ds_val))
print("feature dims:", ds_tr.X.shape[1], "target dims:", ds_tr.y.shape[1])


# %%
# One sample sanity
x0, y0 = ds_tr[0]
print(x0.shape, y0.shape, x0.dtype, y0.dtype)
assert torch.isfinite(x0).all() and torch.isfinite(y0).all()
assert ds_tr.X.ndim == 2 and ds_tr.y.ndim == 2


# %%
from __future__ import annotations
from typing import Tuple
import torch
from torch import nn
from torch.utils.data import DataLoader

# --- DataLoaders ---
def make_loaders(ds_tr, ds_val, batch_size: int = 4096) -> Tuple[DataLoader, DataLoader]:
    """Create train/val loaders (safe defaults for notebooks)."""
    pin = torch.cuda.is_available()  # MPS: pin_memory=False
    train_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin, persistent_workers=False)
    val_loader   = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=pin, persistent_workers=False)
    return train_loader, val_loader

# --- Minimal MLP ---
def make_mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...] = (128, 128), dropout: float = 0.0) -> nn.Module:
    """Tiny MLP: ReLU stacks → linear head."""
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        if dropout > 0: layers.append(nn.Dropout(dropout))
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)

# infer dims from dataset
IN_DIM  = ds_tr.X.shape[1]
OUT_DIM = ds_tr.y.shape[1]

train_loader, val_loader = make_loaders(ds_tr, ds_val, batch_size=4096)
model = make_mlp(IN_DIM, OUT_DIM, hidden=(128, 128), dropout=0.0)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")


# %%
xb, yb = next(iter(train_loader))
with torch.no_grad():
    yhat = model(xb)
print("batch:", xb.shape, "pred:", yhat.shape)  # expect [B, 15] -> [B, 2]
assert yhat.shape[1] == OUT_DIM


# %%
from __future__ import annotations
from typing import Iterable
import torch
from torch import nn

# ----- builders -----
def _xavier_init_(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None: nn.init.zeros_(m.bias)

def _mlp(in_dim: int, out_dim: int, hidden: Iterable[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers += [nn.Linear(last, out_dim)]
    net = nn.Sequential(*layers)
    net.apply(_xavier_init_)  # Keras-like (Glorot)
    return net

def make_adam(model: nn.Module, lr: float = 1e-3, betas: tuple[float,float] = (0.9,0.999)):
    return torch.optim.Adam(model.parameters(), lr=lr, betas=betas)

# ----- your TF-equivalent factories -----
def create_model_1_torch(in_dim: int, neurons: int = 50) -> nn.Module:
    # two hidden layers, out=1
    return _mlp(in_dim, 1, [neurons, neurons])

def create_model_1a_torch(in_dim: int, neurons: int = 50) -> nn.Module:
    # two hidden layers, out=2
    return _mlp(in_dim, 2, [neurons, neurons])

def create_model_2lay_sig_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    # two hidden, out=2
    return _mlp(in_dim, 2, [neurons, neurons])

def create_model_4lay_sig_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    # four hidden, out=2
    return _mlp(in_dim, 2, [neurons, neurons, neurons, neurons])

def create_model_2lay_source_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    # two hidden, out=1   (added: matches your usage)
    return _mlp(in_dim, 1, [neurons, neurons])

def create_model_4lay_source_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    # four hidden, out=1
    return _mlp(in_dim, 1, [neurons, neurons, neurons, neurons])

# ----- instantiate your named models with correct input dims -----
IN_fw16_2A = train_n4096l_fw16_sig_model2A_X.shape[1]  # 6
IN_fw32_2A = train_n4096l_fw32_sig_model2A_X.shape[1]  # 6
IN_fw16_2B = train_n4096l_fw16_sig_model2B_X.shape[1]  # 15
IN_fw32_2B = train_n4096l_fw32_sig_model2B_X.shape[1]  # 15
IN_src16   = train_n4096l_fw16_source_model2B_X.shape[1]  # 16
IN_src32   = train_n4096l_fw32_source_model2B_X.shape[1]  # 16

NN_n4096l_fw16_sig_model2A = create_model_2lay_sig_torch(IN_fw16_2A, neurons=50)
NN_n4096l_fw32_sig_model2A = create_model_2lay_sig_torch(IN_fw32_2A, neurons=50)

NN_n4096l_fw16_sig_model2B = create_model_2lay_sig_torch(IN_fw16_2B, neurons=50)
NN_n4096l_fw32_sig_model2B = create_model_2lay_sig_torch(IN_fw32_2B, neurons=50)

NN_n4096l_fw16_source_model2B = create_model_2lay_source_torch(IN_src16, neurons=50)
NN_n4096l_fw32_source_model2B = create_model_2lay_source_torch(IN_src32, neurons=50)

# move to device (assumes DEVICE from earlier cell)
for m in [
    NN_n4096l_fw16_sig_model2A, NN_n4096l_fw32_sig_model2A,
    NN_n4096l_fw16_sig_model2B, NN_n4096l_fw32_sig_model2B,
    NN_n4096l_fw16_source_model2B, NN_n4096l_fw32_source_model2B,
]:
    m.to(DEVICE)

criterion = nn.MSELoss()  # same as tf.keras MSE


# %%
with torch.no_grad():
    xb = torch.randn(8, IN_fw16_2B, device=DEVICE)
    yb = NN_n4096l_fw16_sig_model2B(xb)
    print("fw16 2B:", xb.shape, "->", yb.shape)   # [8,15] -> [8,2]

    xb = torch.randn(8, IN_src32, device=DEVICE)
    yb = NN_n4096l_fw32_source_model2B(xb)
    print("src32 :", xb.shape, "->", yb.shape)     # [8,16] -> [8,1]


# %%
