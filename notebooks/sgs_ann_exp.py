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
# === Cell D: device + loaders + minimal MLP ===
from __future__ import annotations
import os, torch
from torch import nn
from torch.utils.data import DataLoader

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # harmless on other backends

def select_device(force: str | None = None) -> torch.device:
    if force == "cpu":  return torch.device("cpu")
    if force == "mps":  return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if force == "cuda": return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def make_loaders(ds_tr, ds_val, batch_size: int = 2048, device: torch.device | None = None):
    dev = device or DEVICE
    pin = (dev.type == "cuda")
    train_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin, persistent_workers=False)
    val_loader   = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=pin, persistent_workers=False)
    return train_loader, val_loader

def make_mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...] = (128, 128), dropout: float = 0.0) -> nn.Module:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        if dropout > 0: layers.append(nn.Dropout(dropout))
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)

DEVICE = select_device(force="cpu")  # ← change to "mps" to try Apple GPU
print("Using device:", DEVICE)


# %%
_ = make_mlp(15, 2)  # build ok


# %%
# === Cell E: builders mirroring your Keras models ===
from __future__ import annotations
from torch import nn

def _xavier_init_(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None: nn.init.zeros_(m.bias)

def _mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    net = nn.Sequential(*layers).apply(_xavier_init_)
    return net

def create_model_2lay_sig_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 2, (neurons, neurons))

def create_model_4lay_sig_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 2, (neurons, neurons, neurons, neurons))

def create_model_2lay_source_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 1, (neurons, neurons))

def create_model_4lay_source_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 1, (neurons, neurons, neurons, neurons))



# %%
m = create_model_2lay_sig_torch(15, neurons=50).to(DEVICE)
print(sum(p.numel() for p in m.parameters()))


# %%
# === Cell F: training utils ===
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import io, json, numpy as np, torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

ARTIFACTS = Path("artifacts"); ARTIFACTS.mkdir(exist_ok=True)
TB_DIR = ARTIFACTS / "tb_runs"; TB_DIR.mkdir(parents=True, exist_ok=True)
SM_DIR = Path("saved_models"); SM_DIR.mkdir(exist_ok=True)

def count_params(m: nn.Module) -> int: return sum(p.numel() for p in m.parameters())

def model_info(model: nn.Module, in_dim: int) -> str:
    s = io.StringIO()
    s.write(str(model) + "\n")
    s.write(f"Total params: {count_params(model):,}\n")
    with torch.no_grad():
        x = torch.randn(1, in_dim, device=next(model.parameters()).device)
        y = model(x)
        s.write(f"Forward: (1,{in_dim}) -> {tuple(y.shape)}\n")
    return s.getvalue()

# --- drop-in: JSON-safe save_model ---
import json, numpy as np
from typing import Any, Dict

def _to_jsonable(obj: Any):
    """Recursively convert NumPy types to JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj

def save_model(model: nn.Module, path: Path, meta: Dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    if meta is not None:
        meta_json = _to_jsonable(meta)
        (path.with_suffix(".meta.json")).write_text(json.dumps(meta_json, indent=2))


def load_model(model: nn.Module, path: Path) -> nn.Module:
    model.load_state_dict(torch.load(path, map_location=next(model.parameters()).device))
    model.eval(); return model

def prepare_xy(X_all: np.ndarray, y_all: np.ndarray, *, val_frac: float = 0.1, seed: int = 42, normalize: bool = False):
    X_tr, y_tr, X_val, y_val = train_val_split(X_all, y_all, val_frac, seed)
    if not normalize:
        return (ArrayDataset(X_tr.astype(np.float32), y_tr.astype(np.float32)),
                ArrayDataset(X_val.astype(np.float32), y_val.astype(np.float32)),
                {"normalized": False})
    # standardize both X and y (fit on train), store scalers
    EPS = 1e-8
    xm, xs = fit_standardizer(X_tr)
    ym = y_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    ys = y_tr.std(axis=0,  dtype=np.float64).astype(np.float32)
    ys = np.where(ys < EPS, 1.0, ys).astype(np.float32)
    X_tr_s = apply_standardizer(X_tr, xm, xs); X_val_s = apply_standardizer(X_val, xm, xs)
    y_tr_s = ((y_tr - ym)/ys).astype(np.float32); y_val_s = ((y_val - ym)/ys).astype(np.float32)
    return (ArrayDataset(X_tr_s, y_tr_s),
            ArrayDataset(X_val_s, y_val_s),
            {"normalized": True, "x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys})

def train_model(
    model: nn.Module, train_loader, val_loader, *,
    epochs: int, lr: float, patience: int, clip_grad: float | None,
    log_name: str, device: torch.device, batch_size: int, normalize: bool
) -> Dict[str, list]:
    crit = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9,0.999))
    writer = SummaryWriter(log_dir=TB_DIR / log_name)
    print(f"[train] device={device.type}  epochs={epochs}  batch={batch_size}  "
          f"lr={lr:.1e}  patience={patience}  clip_grad={clip_grad}  normalize={normalize}")
    best_val, wait, best_state = float("inf"), 0, {k:v.clone() for k,v in model.state_dict().items()}
    hist = {"train": [], "val": []}

    for ep in range(1, epochs+1):
        model.train()
        tr_sum = tr_n = 0.0, 0
        tr_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            if clip_grad is not None: nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            opt.step()
            tr_sum += loss.item() * xb.size(0); tr_n += xb.size(0)
        tr_loss = tr_sum / max(1, tr_n)

        model.eval(); va_sum = va_n = 0.0, 0
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va = crit(model(xb), yb)
                va_sum += va.item() * xb.size(0); va_n += xb.size(0)
        val_loss = va_sum / max(1, va_n)

        hist["train"].append(tr_loss); hist["val"].append(val_loss)
        writer.add_scalar("loss/train", tr_loss, ep)
        writer.add_scalar("loss/val", val_loss, ep)

        if val_loss < best_val - 1e-8:
            best_val, best_state, wait = val_loss, {k:v.clone() for k,v in model.state_dict().items()}, 0
        else:
            wait += 1
        print(f"[{ep:03d}/{epochs}] train={tr_loss:.6e}  val={val_loss:.6e}  best={best_val:.6e}  patience={patience-wait}")
        if wait >= patience:
            print("Early stopping."); break

    model.load_state_dict(best_state); writer.close()
    return hist

def unscale_y(y_scaled: np.ndarray, meta: dict) -> np.ndarray:
    if not meta.get("normalized", False): return y_scaled
    ys = np.asarray(meta["y_std"], np.float32); ym = np.asarray(meta["y_mean"], np.float32)
    return y_scaled * ys + ym



# %%
print("Utils ready:", TB_DIR.exists(), SM_DIR.exists())


# %%
# === Cell H: train one model (fw16_2B) ===
from __future__ import annotations
from pathlib import Path
import numpy as np, torch
from torch import nn

CONF = {
    "device_force": "cpu",   # "cpu" | "mps" | "cuda"
    "normalize":   True,    # match TF default; set True to standardize X & y
    "batch_size":  512,
    "epochs":      10,
    "lr":          1e-3,
    "patience":    20,
    "clip_grad":   0.5,
    "neurons":     50,
    "log_name":    "fw16_2B",
    "save_name":   "fw16_2B.pt",
}

DEVICE = select_device(force=CONF["device_force"])
print("CONF:", {k: v for k,v in CONF.items() if k not in {"save_name"}})
print("Using device:", DEVICE)

# pick data (fw16_2B)
X_all = train_n4096l_fw16_sig_model2B_X;  y_all = train_n4096l_fw16_sig_model2B_y
IN_DIM, OUT_DIM = X_all.shape[1], 2

# prep data
ds_tr, ds_val, meta = prepare_xy(X_all, y_all, val_frac=0.1, seed=42, normalize=CONF["normalize"])
train_loader, val_loader = make_loaders(ds_tr, ds_val, batch_size=CONF["batch_size"], device=DEVICE)

# model + info
model = create_model_2lay_sig_torch(IN_DIM, neurons=CONF["neurons"]).to(DEVICE)
print(model_info(model, IN_DIM))

# quick probe
xb, yb = next(iter(train_loader)); xb, yb = xb.to(DEVICE), yb.to(DEVICE)
with torch.no_grad():
    probe_loss = nn.MSELoss()(model(xb), yb).item()
print("probe loss:", probe_loss)

# train
hist = train_model(
    model, train_loader, val_loader,
    epochs=CONF["epochs"], lr=CONF["lr"], patience=CONF["patience"],
    clip_grad=CONF["clip_grad"], log_name=CONF["log_name"],
    device=DEVICE, batch_size=CONF["batch_size"], normalize=CONF["normalize"]
)

# save + meta
meta_to_save = dict(meta)
meta_to_save.update({"normalized": CONF["normalize"], "in_dim": IN_DIM, "out_dim": OUT_DIM, "neurons": CONF["neurons"]})
save_path = SM_DIR / CONF["save_name"]
save_model(model, save_path, meta_to_save)
print("Saved:", save_path)

# reload + forward unscaled
model2 = create_model_2lay_sig_torch(IN_DIM, neurons=CONF["neurons"]).to(DEVICE)
load_model(model2, save_path)
with torch.no_grad():
    y_scaled = model2(xb).cpu().numpy()
y_pred = unscale_y(y_scaled, meta_to_save)
print("pred shape:", y_pred.shape)


# %%
# Run, watch printed hyperparams/device and TB logs under artifacts/tb_runs/CONF["log_name"]


# %%
from torch.utils.tensorboard import SummaryWriter
import torch, numpy as np

w = SummaryWriter("artifacts/tb_runs/sanity_no_tf")
for step in range(5):
    w.add_scalar("demo/loss", float(np.exp(-step)), step)
    w.add_histogram("demo/weights", torch.randn(512), step)
w.close()
print("Wrote logs to artifacts/tb_runs/sanity_no_tf")


# %%
# === Cell I: train multiple tasks ===
from __future__ import annotations
from typing import Callable, Iterable
import numpy as np, torch
from torch import nn

TASKS = {
    "fw16_2A": (train_n4096l_fw16_sig_model2A_X, train_n4096l_fw16_sig_model2A_y,
                lambda d, n: create_model_2lay_sig_torch(d, neurons=n), 2),
    "fw32_2A": (train_n4096l_fw32_sig_model2A_X, train_n4096l_fw32_sig_model2A_y,
                lambda d, n: create_model_2lay_sig_torch(d, neurons=n), 2),
    "fw16_2B": (train_n4096l_fw16_sig_model2B_X, train_n4096l_fw16_sig_model2B_y,
                lambda d, n: create_model_2lay_sig_torch(d, neurons=n), 2),
    "fw32_2B": (train_n4096l_fw32_sig_model2B_X, train_n4096l_fw32_sig_model2B_y,
                lambda d, n: create_model_2lay_sig_torch(d, neurons=n), 2),
    "src16":   (train_n4096l_fw16_source_model2B_X, train_n4096l_fw16_source_model2B_y,
                lambda d, n: create_model_2lay_source_torch(d, neurons=n), 1),
    "src32":   (train_n4096l_fw32_source_model2B_X, train_n4096l_fw32_source_model2B_y,
                lambda d, n: create_model_2lay_source_torch(d, neurons=n), 1),
}

def train_task(name: str, CONF: dict):
    DEVICE = select_device(force=CONF["device_force"])
    X, y, builder, out_dim = TASKS[name]
    ds_tr, ds_val, meta = prepare_xy(X, y, val_frac=0.1, seed=42, normalize=CONF["normalize"])
    tl, vl = make_loaders(ds_tr, ds_val, batch_size=CONF["batch_size"], device=DEVICE)
    in_dim = X.shape[1]
    model = builder(in_dim, CONF["neurons"]).to(DEVICE)
    print(f"\n=== {name} ==="); print(model_info(model, in_dim))
    hist = train_model(model, tl, vl,
                       epochs=CONF["epochs"], lr=CONF["lr"], patience=CONF["patience"],
                       clip_grad=CONF["clip_grad"], log_name=name,
                       device=DEVICE, batch_size=CONF["batch_size"], normalize=CONF["normalize"])
    meta_to_save = dict(meta); meta_to_save.update({"normalized": CONF["normalize"], "in_dim": in_dim, "out_dim": out_dim, "neurons": CONF["neurons"]})
    save_model(model, SM_DIR / f"{name}.pt", meta_to_save)
    print("Saved:", SM_DIR / f"{name}.pt")
    return hist

def train_many(names: Iterable[str], CONF: dict):
    return {n: train_task(n, CONF) for n in names}

# Usage examples:
# train_task("fw16_2B", CONF)
# train_many(["fw16_2A", "fw32_2A"], CONF)

