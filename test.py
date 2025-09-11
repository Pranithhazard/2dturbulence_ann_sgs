from __future__ import annotations
from pathlib import Path
import argparse, json, numpy as np, torch
from torch import nn
from config import TrainConfig
from datasets import get_task_data, prepare_xy
from models import create_model_2lay_sig_torch, create_model_2lay_source_torch
from utils import select_device, load_model, unscale_y

def cfg_from_yaml(path: str | None) -> TrainConfig:
    if not path:
        return TrainConfig()
    import yaml
    data = yaml.safe_load(open(path))
    return TrainConfig(**data)

def build(in_dim:int, out_dim:int, neurons:int):
    return (create_model_2lay_sig_torch if out_dim==2 else create_model_2lay_source_torch)(in_dim, neurons=neurons)

def evaluate(cfg: TrainConfig) -> None:
    device = select_device(cfg.device_force)
    X, y, in_dim, out_dim = get_task_data(cfg)
    _, ds_val, meta = prepare_xy(X, y, cfg=cfg)   # only val set matters
    val_loader = torch.utils.data.DataLoader(ds_val, batch_size=4096, shuffle=False, num_workers=0)

    path = cfg.save_dir / f"{cfg.task}.pt"
    meta_json = json.loads((path.with_suffix(".meta.json")).read_text())
    model = build(in_dim, out_dim, meta_json.get("neurons", cfg.neurons)).to(device)
    load_model(model, path)

    mse_sum = mae_sum = n = 0.0, 0.0, 0
    mse_sum, mae_sum, n = 0.0, 0.0, 0
    crit = nn.MSELoss(reduction="sum")
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb).cpu().numpy(); y_true = yb.cpu().numpy()
            if meta_json.get("normalized", False):
                pred = unscale_y(pred, meta_json); y_true = unscale_y(y_true, meta_json)
            mse_sum += float(((pred - y_true)**2).sum()); mae_sum += float(np.abs(pred - y_true).sum()); n += pred.size
    rmse = np.sqrt(mse_sum / n); mae = mae_sum / n
    print(f"[{cfg.task}] RMSE={rmse:.6e}  MAE={mae:.6e}")

if __name__ == "__main__":
    CFG_YAML = "config.train.yaml"
    cfg = cfg_from_yaml(CFG_YAML)
    evaluate(cfg)

