from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple
import json, random, numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader

def set_seed(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def select_device(force: str | None = None) -> torch.device:
    if force == "cpu":  return torch.device("cpu")
    if force == "mps":  return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if force == "cuda": return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def make_loaders(ds_tr, ds_val, batch_size: int, device: torch.device) -> tuple[DataLoader, DataLoader]:
    pin = (device.type == "cuda")
    tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=pin, persistent_workers=False)
    va = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin, persistent_workers=False)
    return tr, va

def ensure_dirs(tb_dir: Path, save_dir: Path) -> None:
    tb_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

def count_params(m: nn.Module) -> int: return sum(p.numel() for p in m.parameters())

def model_info(model: nn.Module, in_dim: int) -> str:
    s = [str(model), f"Total params: {count_params(model):,}"]
    with torch.no_grad():
        x = torch.randn(1, in_dim, device=next(model.parameters()).device)
        y = model(x); s += [f"Forward: (1,{in_dim}) -> {tuple(y.shape)}"]
    return "\n".join(s)

# ---- save/load (JSON-safe meta) ----
def _to_jsonable(obj: Any):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)): return obj.item()
    if isinstance(obj, dict):  return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_to_jsonable(v) for v in obj]
    return obj

def save_model(model: nn.Module, path: Path, meta: Dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    if meta is not None:
        (path.with_suffix(".meta.json")).write_text(json.dumps(_to_jsonable(meta), indent=2))

def load_model(model: nn.Module, path: Path) -> nn.Module:
    model.load_state_dict(torch.load(path, map_location=next(model.parameters()).device)); model.eval(); return model

def unscale_y(y_scaled: np.ndarray, meta: dict) -> np.ndarray:
    if not meta.get("normalized", False): return y_scaled
    ys = np.asarray(meta["y_std"], np.float32); ym = np.asarray(meta["y_mean"], np.float32)
    return y_scaled * ys + ym
