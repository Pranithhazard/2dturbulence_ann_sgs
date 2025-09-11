# train_lightning.py
from __future__ import annotations
from pathlib import Path
from dataclasses import asdict
import json
import sys
import argparse
import numpy as np
import torch
from torch import nn
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from config import TrainConfig
from datasets import get_task_data, prepare_xy
from models import (
    create_model_2lay_sig_torch,
    create_model_2lay_source_torch,
)
from utils import (
    set_seed,
    select_device,
    ensure_dirs,
    make_loaders,
    model_info,
    save_model,
)

# -------------------- YAML override --------------------
def cfg_from_yaml(path: str | None) -> TrainConfig:
    """Load TrainConfig from YAML (optional). If path is None, return defaults."""
    if not path:
        return TrainConfig()
    try:
        import yaml  # optional dep
    except Exception as e:
        raise RuntimeError("PyYAML not installed. `pip install pyyaml`") from e

    data = yaml.safe_load(open(path, "r"))
    # Coerce path-like entries if provided
    for k in ("raw_dir", "tb_dir", "save_dir"):
        if k in data and data[k] is not None:
            data[k] = Path(data[k])
    return TrainConfig(**data)


# -------------------- Lightning Module --------------------
class Regressor(L.LightningModule):
    def __init__(self, net: nn.Module, lr: float = 3e-4):
        super().__init__()
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        self.crit = nn.MSELoss()

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        yhat = self.net(x)
        loss = self.crit(yhat, y)
        # Use "train_loss" / "val_loss" for callbacks compatibility
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        yhat = self.net(x)
        loss = self.crit(yhat, y)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr, betas=(0.9, 0.999))


# -------------------- Builder helpers --------------------
def build_model(in_dim: int, out_dim: int, neurons: int) -> nn.Module:
    make = create_model_2lay_sig_torch if out_dim == 2 else create_model_2lay_source_torch
    return make(in_dim, neurons=neurons)


def pretty_cfg(cfg: TrainConfig) -> str:
    d = asdict(cfg)
    # shorten paths for print
    for k in ("raw_dir", "tb_dir", "save_dir"):
        d[k] = str(d[k])
    return json.dumps(d, indent=2)


# -------------------- Main runner --------------------
def run(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = select_device(cfg.device_force)
    ensure_dirs(cfg.tb_dir, cfg.save_dir)

    # Data
    X, y, in_dim, out_dim = get_task_data(cfg)
    ds_tr, ds_val, meta = prepare_xy(X, y, cfg=cfg)
    tr_loader, va_loader = make_loaders(ds_tr, ds_val, batch_size=cfg.batch_size, device=device)

    # Model
    net = build_model(in_dim, out_dim, cfg.neurons)
    print(model_info(net, in_dim))
    lit = Regressor(net, lr=cfg.lr)

    # Logging & callbacks
    logger = TensorBoardLogger(save_dir=str(cfg.tb_dir), name=cfg.task, default_hp_metric=False)
    ckpt = ModelCheckpoint(
        dirpath=str(cfg.save_dir),
        filename=f"{cfg.task}",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )
    es = EarlyStopping(monitor="val_loss", mode="min", patience=cfg.patience)

    # Trainer
    accel = device.type  # "cpu" | "cuda" | "mps"
    trainer = L.Trainer(
        max_epochs=cfg.epochs,
        accelerator=accel,
        devices=1,
        logger=logger,
        callbacks=[ckpt, es],
        gradient_clip_val=(cfg.clip_grad if cfg.clip_grad is not None else 0.0),
        log_every_n_steps=50,
        deterministic=True,
        enable_model_summary=True,
    )

    print("[config]\n" + pretty_cfg(cfg))
    print(f"[train] accelerator={accel} epochs={cfg.epochs} batch={cfg.batch_size} "
          f"lr={cfg.lr:.1e} patience={cfg.patience} clip_grad={cfg.clip_grad} normalize={cfg.normalize}")

    # Fit
    trainer.fit(lit, train_dataloaders=tr_loader, val_dataloaders=va_loader)

    # Save plain .pt + meta (keeps your previous loading pipeline intact)
    meta_to_save = dict(meta)
    meta_to_save.update({
        "normalized": cfg.normalize,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "neurons": cfg.neurons,
    })
    save_path = cfg.save_dir / f"{cfg.task}.pt"
    save_model(lit.net, save_path, meta_to_save)
    print("Saved:", save_path)


# -------------------- CLI --------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Lightning trainer with optional YAML config.")
    ap.add_argument("--config", type=str, default=None, help="Path to YAML file (optional).")
    args = ap.parse_args()

    cfg = cfg_from_yaml(args.config)  # TrainConfig() if None
    run(cfg)
