from __future__ import annotations
from pathlib import Path
from typing import Tuple
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from config import TrainConfig

EPS = 1e-8

# ----- I/O -----
def load_dat(path: Path) -> np.ndarray:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    return df.to_numpy()

def _load_sig_fw16(raw: Path) -> np.ndarray:
    a = load_dat(raw / "upd2_n4096l_fw16_PartialTrainData_sig1.dat")
    b = load_dat(raw / "upd2_n4096l_fw16_PartialTrainData_sig2.dat")
    return np.concatenate([a, b], axis=0)

def _load_sig_fw32(raw: Path) -> np.ndarray:
    a = load_dat(raw / "upd2_n4096l_fw32_PartialTrainData_sig1.dat")
    b = load_dat(raw / "upd2_n4096l_fw32_PartialTrainData_sig2.dat")
    return np.concatenate([a, b], axis=0)

def _load_src_fw16(raw: Path) -> np.ndarray:
    return load_dat(raw / "upd_n4096l_fw16_PartialTrainData_sourceterm.dat")

def _load_src_fw32(raw: Path) -> np.ndarray:
    return load_dat(raw / "upd_n4096l_fw32_PartialTrainData_sourceterm.dat")

# ----- Feature/target slicing (match notebook) -----
def get_task_data(cfg: TrainConfig) -> tuple[np.ndarray, np.ndarray, int, int]:
    raw = cfg.raw_dir
    if cfg.task == "fw16_2A":
        d = _load_sig_fw16(raw);  X = d[:, [3,4,8,9,10,11]]; y = d[:, [0,1]]; return X, y, X.shape[1], 2
    if cfg.task == "fw32_2A":
        d = _load_sig_fw32(raw);  X = d[:, [4,5,9,10,11,12]]; y = d[:, [0,1]]; return X, y, X.shape[1], 2
    if cfg.task == "fw16_2B":
        d = _load_sig_fw16(raw);  X = d[:, 3:18];                y = d[:, [0,1]]; return X, y, X.shape[1], 2
    if cfg.task == "fw32_2B":
        d = _load_sig_fw32(raw);  X = d[:, 4:19];                y = d[:, [0,1]]; return X, y, X.shape[1], 2
    if cfg.task == "src16":
        d = _load_src_fw16(raw);  X = d[:, 1:17];                y = -d[:, 0];    return X, y, X.shape[1], 1
    if cfg.task == "src32":
        d = _load_src_fw32(raw);  X = d[:, 1:17];                y = -d[:, 0];    return X, y, X.shape[1], 1
    raise ValueError(f"Unknown task: {cfg.task}")

# ----- splits/scalers/dataset -----
def train_val_split(X: np.ndarray, y: np.ndarray, val_frac: float, seed: int):
    n = X.shape[0]; idx = np.arange(n); rng = np.random.default_rng(seed); rng.shuffle(idx)
    n_val = int(n * val_frac); val_idx, tr_idx = idx[:n_val], idx[n_val:]
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]

def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0, dtype=np.float64); std = X.std(axis=0, dtype=np.float64)
    return mean.astype(np.float32), np.where(std < EPS, 1.0, std).astype(np.float32)

def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)

class ArrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = None if y is None else torch.from_numpy(y.astype(np.float32).reshape(len(y), -1))
    def __len__(self) -> int: return self.X.shape[0]
    def __getitem__(self, i: int): return (self.X[i], self.y[i]) if self.y is not None else self.X[i]

def prepare_xy(X_all: np.ndarray, y_all: np.ndarray, *, cfg: TrainConfig):
    X_tr, y_tr, X_val, y_val = train_val_split(X_all, y_all, cfg.val_frac, cfg.seed)
    if not cfg.normalize:
        return ArrayDataset(X_tr, y_tr), ArrayDataset(X_val, y_val), {"normalized": False}
    xm, xs = fit_standardizer(X_tr)
    ym = y_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    ys = y_tr.std(axis=0,  dtype=np.float64).astype(np.float32); ys = np.where(ys < EPS, 1.0, ys).astype(np.float32)
    X_tr_s, X_val_s = apply_standardizer(X_tr, xm, xs), apply_standardizer(X_val, xm, xs)
    y_tr_s, y_val_s = ((y_tr - ym)/ys).astype(np.float32), ((y_val - ym)/ys).astype(np.float32)
    ds_tr, ds_val = ArrayDataset(X_tr_s, y_tr_s), ArrayDataset(X_val_s, y_val_s)
    scalers = {"normalized": True, "x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys}
    return ds_tr, ds_val, scalers
