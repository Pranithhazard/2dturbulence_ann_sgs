"""
SGS model definitions, data loading, and utilities.
Everything you need in one file for simplicity.
"""
from pathlib import Path
from typing import Tuple, Dict
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

# ============================================================================
# Device & Reproducibility
# ============================================================================

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(device_name: str = 'auto') -> torch.device:
    """Get PyTorch device."""
    if device_name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_name)

# ============================================================================
# Data Loading
# ============================================================================

def load_dat_file(filepath: Path) -> np.ndarray:
    """Load whitespace-delimited .dat file."""
    df = pd.read_csv(filepath, sep=r'\s+', header=None, engine='python')
    return df.to_numpy()

def load_task_data(task: str, data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load X and y for a specific task.

    Tasks:
        - fw16_2A, fw32_2A: Stress models with 6 inputs
        - fw16_2B, fw32_2B: Stress models with 15 inputs
        - src16, src32: Source term models

    Returns:
        X: Input features (N x input_dim)
        y: Target values (N x output_dim)
    """
    # Load raw data files
    if 'fw16' in task:
        sig1 = load_dat_file(data_dir / 'upd2_n4096l_fw16_PartialTrainData_sig1.dat')
        sig2 = load_dat_file(data_dir / 'upd2_n4096l_fw16_PartialTrainData_sig2.dat')
        data = np.concatenate([sig1, sig2], axis=0)
    elif 'fw32' in task:
        sig1 = load_dat_file(data_dir / 'upd2_n4096l_fw32_PartialTrainData_sig1.dat')
        sig2 = load_dat_file(data_dir / 'upd2_n4096l_fw32_PartialTrainData_sig2.dat')
        data = np.concatenate([sig1, sig2], axis=0)

    # Extract features and targets based on task
    if task == 'fw16_2A':
        X = data[:, [3, 4, 8, 9, 10, 11]]
        y = data[:, [0, 1]]
    elif task == 'fw16_2B':
        X = data[:, 3:18]
        y = data[:, [0, 1]]
    elif task == 'fw32_2A':
        X = data[:, [4, 5, 9, 10, 11, 12]]
        y = data[:, [0, 1]]
    elif task == 'fw32_2B':
        X = data[:, 4:19]
        y = data[:, [0, 1]]
    elif task == 'src16':
        data = load_dat_file(data_dir / 'upd_n4096l_fw16_PartialTrainData_sourceterm.dat')
        X = data[:, 1:17]
        y = -data[:, 0]
    elif task == 'src32':
        data = load_dat_file(data_dir / 'upd_n4096l_fw32_PartialTrainData_sourceterm.dat')
        X = data[:, 1:17]
        y = -data[:, 0]
    else:
        raise ValueError(f"Unknown task: {task}")

    # Ensure y is 2D
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    return X, y

# ============================================================================
# Data Preprocessing
# ============================================================================

class TensorDataset(Dataset):
    """Simple PyTorch dataset from numpy arrays."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def normalize_data(X_train: np.ndarray, X_val: np.ndarray,
                  y_train: np.ndarray, y_val: np.ndarray) -> Tuple:
    """
    Standardize data using training set statistics.

    Returns normalized arrays and scaler parameters.
    """
    # Compute statistics from training set
    X_mean = X_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = X_train.std(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_std < 1e-8, 1.0, X_std)  # Avoid division by zero

    y_mean = y_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    y_std = y_train.std(axis=0, dtype=np.float64).astype(np.float32)
    y_std = np.where(y_std < 1e-8, 1.0, y_std)

    # Apply normalization
    X_train_norm = (X_train - X_mean) / X_std
    X_val_norm = (X_val - X_mean) / X_std
    y_train_norm = (y_train - y_mean) / y_std
    y_val_norm = (y_val - y_mean) / y_std

    scalers = {
        'X_mean': X_mean, 'X_std': X_std,
        'y_mean': y_mean, 'y_std': y_std
    }

    return X_train_norm, X_val_norm, y_train_norm, y_val_norm, scalers

def prepare_datasets(X: np.ndarray, y: np.ndarray,
                    val_split: float = 0.1,
                    normalize: bool = True,
                    seed: int = 42) -> Tuple[Dataset, Dataset, Dict]:
    """
    Split data into train/val and optionally normalize.

    Returns:
        train_dataset, val_dataset, scalers (dict)
    """
    # Shuffle and split
    n_samples = len(X)
    indices = np.arange(n_samples)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    n_val = int(n_samples * val_split)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Normalize if requested
    scalers = {'normalized': normalize}
    if normalize:
        X_train, X_val, y_train, y_val, norm_params = normalize_data(
            X_train, X_val, y_train, y_val
        )
        scalers.update(norm_params)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    return train_dataset, val_dataset, scalers

# ============================================================================
# Model Definition
# ============================================================================

class SGSModel(nn.Module):
    """
    Simple 2-layer MLP for SGS modeling.

    Architecture:
        Input → Dense(neurons, ReLU) → Dense(neurons, ReLU) → Output
    """
    def __init__(self, input_dim: int, output_dim: int, hidden_neurons: int = 50):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_neurons),
            nn.ReLU(),
            nn.Linear(hidden_neurons, hidden_neurons),
            nn.ReLU(),
            nn.Linear(hidden_neurons, output_dim)
        )

        # Initialize weights with Xavier/Glorot initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)

# ============================================================================
# Utility Functions
# ============================================================================

def denormalize_predictions(y_pred: np.ndarray, scalers: Dict) -> np.ndarray:
    """Convert normalized predictions back to original scale."""
    if not scalers.get('normalized', False):
        return y_pred

    y_mean = scalers['y_mean']
    y_std = scalers['y_std']
    return y_pred * y_std + y_mean

def print_model_architecture(model: nn.Module, input_dim: int, output_dim: int,
                            hidden_neurons: int, style: str = 'detailed') -> None:
    """
    Print model architecture in a visually appealing way.

    Args:
        model: The neural network model
        input_dim: Number of input features
        output_dim: Number of output features
        hidden_neurons: Number of neurons in hidden layers
        style: 'simple', 'detailed', or 'ascii'
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if style == 'simple':
        print(f"\nModel: {input_dim} → {hidden_neurons} → {hidden_neurons} → {output_dim}")
        print(f"Total parameters: {total_params:,}")
        return

    if style == 'ascii':
        print("\n" + "="*60)
        print("MODEL ARCHITECTURE".center(60))
        print("="*60)

        # Input layer
        print("\n┌" + "─"*56 + "┐")
        print(f"│  INPUT LAYER{' '*43}│")
        print(f"│  Dimensions: {input_dim} features{' '*(36-len(str(input_dim)))}│")
        print("└" + "─"*56 + "┘")
        print("      │")
        print("      ↓")

        # Hidden layer 1
        print("┌" + "─"*56 + "┐")
        print(f"│  HIDDEN LAYER 1{' '*40}│")
        print(f"│  Neurons: {hidden_neurons}{' '*(43-len(str(hidden_neurons)))}│")
        print(f"│  Activation: ReLU{' '*38}│")
        print(f"│  Parameters: {input_dim * hidden_neurons + hidden_neurons:,} (weights + biases){' '*(17-len(f'{input_dim * hidden_neurons + hidden_neurons:,}'))}│")
        print("└" + "─"*56 + "┘")
        print("      │")
        print("      ↓")

        # Hidden layer 2
        print("┌" + "─"*56 + "┐")
        print(f"│  HIDDEN LAYER 2{' '*40}│")
        print(f"│  Neurons: {hidden_neurons}{' '*(43-len(str(hidden_neurons)))}│")
        print(f"│  Activation: ReLU{' '*38}│")
        print(f"│  Parameters: {hidden_neurons * hidden_neurons + hidden_neurons:,} (weights + biases){' '*(17-len(f'{hidden_neurons * hidden_neurons + hidden_neurons:,}'))}│")
        print("└" + "─"*56 + "┘")
        print("      │")
        print("      ↓")

        # Output layer
        print("┌" + "─"*56 + "┐")
        print(f"│  OUTPUT LAYER{' '*42}│")
        value_str = 'value' if output_dim == 1 else 'values'
        spacing = 38 - len(str(output_dim)) - len(value_str)
        print(f"│  Dimensions: {output_dim} {value_str}{' '*spacing}│")
        print(f"│  Activation: Linear (no activation){' '*18}│")
        print(f"│  Parameters: {hidden_neurons * output_dim + output_dim:,} (weights + biases){' '*(17-len(f'{hidden_neurons * output_dim + output_dim:,}'))}│")
        print("└" + "─"*56 + "┘")

        print("\n" + "─"*60)
        print(f"Total Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print("─"*60 + "\n")

    elif style == 'detailed':
        print("\n" + "="*70)
        print("MODEL ARCHITECTURE SUMMARY".center(70))
        print("="*70)

        # Layer-by-layer breakdown
        print(f"\n{'Layer':<20} {'Type':<15} {'Output Shape':<20} {'Params':<10}")
        print("-"*70)

        # Input
        print(f"{'Input':<20} {'—':<15} {f'(batch, {input_dim})':<20} {'0':<10}")

        # Dense 1
        params_1 = input_dim * hidden_neurons + hidden_neurons
        print(f"{'Dense_1':<20} {'Linear':<15} {f'(batch, {hidden_neurons})':<20} {f'{params_1:,}':<10}")
        print(f"{'Activation_1':<20} {'ReLU':<15} {f'(batch, {hidden_neurons})':<20} {'0':<10}")

        # Dense 2
        params_2 = hidden_neurons * hidden_neurons + hidden_neurons
        print(f"{'Dense_2':<20} {'Linear':<15} {f'(batch, {hidden_neurons})':<20} {f'{params_2:,}':<10}")
        print(f"{'Activation_2':<20} {'ReLU':<15} {f'(batch, {hidden_neurons})':<20} {'0':<10}")

        # Output
        params_3 = hidden_neurons * output_dim + output_dim
        print(f"{'Output':<20} {'Linear':<15} {f'(batch, {output_dim})':<20} {f'{params_3:,}':<10}")

        print("-"*70)
        print(f"{'TOTAL':<20} {'':<15} {'':<20} {f'{total_params:,}':<10}")
        print("="*70)

        # Additional info
        print(f"\n📊 Model Statistics:")
        print(f"   • Total parameters: {total_params:,}")
        print(f"   • Trainable parameters: {trainable_params:,}")
        print(f"   • Model size (approx): {total_params * 4 / 1024:.2f} KB (float32)")
        print(f"   • Input → Hidden compression: {input_dim/hidden_neurons:.2f}x")
        print(f"   • Hidden → Output compression: {hidden_neurons/output_dim:.2f}x")
        print()

def load_trained_model(checkpoint_path: Path, device: torch.device = None) -> Tuple[nn.Module, Dict]:
    """
    Load a trained model from checkpoint.

    Returns:
        model, checkpoint_dict
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Reconstruct model from config
    config = checkpoint['config']
    task = config['task']

    # Determine input/output dimensions from task
    if 'src' in task:
        output_dim = 1
        input_dim = 16
    else:
        output_dim = 2
        input_dim = 6 if '2A' in task else 15

    model = SGSModel(input_dim, output_dim, hidden_neurons=config['neurons'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model, checkpoint