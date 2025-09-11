from __future__ import annotations
from pathlib import Path
import argparse, numpy as np, torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from config import TrainConfig
from datasets import get_task_data, prepare_xy
from models import create_model_2lay_sig_torch, create_model_2lay_source_torch
from utils import set_seed, select_device, ensure_dirs, make_loaders, model_info, save_model

def cfg_from_yaml(path: str | None) -> TrainConfig:
    if not path:
        return TrainConfig()
    import yaml
    data = yaml.safe_load(open(path))
    return TrainConfig(**data)

def train_model(model: nn.Module, train_loader, val_loader, *, epochs:int, lr:float,
                patience:int, clip_grad:float|None, log_dir:Path, device:torch.device,
                batch_size:int, normalize:bool):
    crit = nn.MSELoss()
    opt  = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9,0.999))
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[train] device={device.type} epochs={epochs} batch={batch_size} lr={lr:.1e} "
          f"patience={patience} clip={clip_grad} normalize={normalize}")
    best_val, wait = float("inf"), 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    hist = {"train": [], "val": []}

    for ep in range(1, epochs+1):
        model.train(); tr_sum = tr_n = 0.0, 0
        tr_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb); loss.backward()
            if clip_grad is not None: nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            opt.step(); tr_sum += loss.item()*xb.size(0); tr_n += xb.size(0)
        tr_loss = tr_sum / max(1, tr_n)

        model.eval(); va_sum = va_n = 0.0, 0
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va = crit(model(xb), yb); va_sum += va.item()*xb.size(0); va_n += xb.size(0)
        val_loss = va_sum / max(1, va_n)

        hist["train"].append(tr_loss); hist["val"].append(val_loss)
        writer.add_scalar("loss/train", tr_loss, ep); writer.add_scalar("loss/val", val_loss, ep)
        improved = val_loss < best_val - 1e-8
        if improved: best_val, best_state, wait = val_loss, {k:v.clone() for k,v in model.state_dict().items()}, 0
        else: wait += 1
        print(f"[{ep:03d}/{epochs}] train={tr_loss:.6e}  val={val_loss:.6e}  best={best_val:.6e}  patience={patience-wait}")
        if wait >= patience: print("Early stopping."); break

    model.load_state_dict(best_state); writer.close(); return hist

def build_model(in_dim:int, out_dim:int, neurons:int) -> nn.Module:
    return (create_model_2lay_sig_torch if out_dim==2 else create_model_2lay_source_torch)(in_dim, neurons=neurons)

def run(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = select_device(cfg.device_force)
    ensure_dirs(cfg.tb_dir, cfg.save_dir)

    X, y, in_dim, out_dim = get_task_data(cfg)
    ds_tr, ds_val, meta = prepare_xy(X, y, cfg=cfg)
    tr, va = make_loaders(ds_tr, ds_val, batch_size=cfg.batch_size, device=device)

    model = build_model(in_dim, out_dim, cfg.neurons).to(device)
    print(model_info(model, in_dim))

    log_dir = cfg.tb_dir / cfg.task
    hist = train_model(model, tr, va, epochs=cfg.epochs, lr=cfg.lr, patience=cfg.patience,
                       clip_grad=cfg.clip_grad, log_dir=log_dir, device=device,
                       batch_size=cfg.batch_size, normalize=cfg.normalize)

    meta_to_save = dict(meta); meta_to_save.update({"normalized": cfg.normalize, "in_dim": in_dim, "out_dim": out_dim, "neurons": cfg.neurons})
    save_path = cfg.save_dir / f"{cfg.task}.pt"
    save_model(model, save_path, meta_to_save)
    print("Saved:", save_path)

if __name__ == "__main__":
    # Change the path below or set to None to use pure defaults
    CFG_YAML = "config.train.yaml"
    cfg = cfg_from_yaml(CFG_YAML)
    run(cfg)

