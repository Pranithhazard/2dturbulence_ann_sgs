from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

@dataclass
class TrainConfig:
    # task & data
    task: str = "fw16_2B"        # {fw16_2A, fw32_2A, fw16_2B, fw32_2B, src16, src32}
    val_frac: float = 0.10
    seed: int = 42
    normalize: bool = True      # set True to standardize X & y

    # training
    device_force: str = "cpu"    # "cpu" | "mps" | "cuda"
    batch_size: int = 256
    epochs: int = 100
    lr: float = 1e-3
    patience: int = 20
    clip_grad: float = 0.5
    neurons: int = 50

    # paths (anchored at repo root)
    raw_dir: Path = ROOT / "data" / "raw"
    tb_dir: Path = ROOT / "artifacts" / "tb_runs"
    save_dir: Path = ROOT / "saved_models"
