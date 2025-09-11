from __future__ import annotations
from torch import nn

def _xavier_init_(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight);
        if m.bias is not None: nn.init.zeros_(m.bias)

def _mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []; last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]; last = h
    layers += [nn.Linear(last, out_dim)]
    return nn.Sequential(*layers).apply(_xavier_init_)

def create_model_2lay_sig_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 2, (neurons, neurons))

def create_model_4lay_sig_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 2, (neurons, neurons, neurons, neurons))

def create_model_2lay_source_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 1, (neurons, neurons))

def create_model_4lay_source_torch(in_dim: int, neurons: int = 64) -> nn.Module:
    return _mlp(in_dim, 1, (neurons, neurons, neurons, neurons))
