"""
Train SGS models using either command-line args OR config file.

Usage:
    # Use config file
    python train.py --config config/training_config.txt

    # Use command line (overrides config)
    python train.py --task fw16_2B --epochs 100

    # Mix both (CLI overrides config file values)
    python train.py --config config/training_config.txt --epochs 200
"""
from pathlib import Path
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from sgs_models import (
    load_task_data,
    prepare_datasets,
    SGSModel,
    get_device,
    set_seed,
    print_model_architecture
)

def load_config(config_path: str = None) -> dict:
    """
    Load configuration from file.
    Returns dict with default values if no config file provided.
    """
    defaults = {
        'task': 'fw16_2B',
        'epochs': 100,
        'batch_size': 256,
        'learning_rate': 0.001,
        'neurons': 50,
        'patience': 20,
        'val_split': 0.1,
        'normalize': True,
        'seed': 42,
        'device': 'auto',
        'data_dir': 'data/raw',
        'save_dir': 'saved_models',
        'log_dir': 'logs',
        'arch_style': 'ascii'
    }

    if config_path and Path(config_path).exists():
        config = {}
        with open(config_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                # Parse key = value
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    # Remove inline comments
                    if '#' in value:
                        value = value.split('#')[0].strip()
                    # Type conversion
                    config[key] = parse_value(value)
        # Merge with defaults
        defaults.update(config)

    return defaults

def parse_value(value: str):
    """Convert string value to appropriate type."""
    value = value.strip()

    # Boolean
    if value.lower() in ('true', 'yes', '1'):
        return True
    if value.lower() in ('false', 'no', '0'):
        return False

    # None/null
    if value.lower() in ('none', 'null'):
        return None

    # Integer
    try:
        return int(value)
    except ValueError:
        pass

    # Float
    try:
        return float(value)
    except ValueError:
        pass

    # String (default)
    return value

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(loader.dataset)

def validate(model, loader, criterion, device):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(loader.dataset)

def train_model(config):
    """Main training function using config dict."""
    # Setup
    set_seed(config['seed'])
    device = get_device(config['device'])
    print(f"Training {config['task']} on {device}")

    # Create directories
    save_dir = Path(config['save_dir'])
    log_dir = Path(config['log_dir']) / config['task']
    save_dir.mkdir(exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    X, y = load_task_data(config['task'], data_dir=Path(config['data_dir']))
    train_dataset, val_dataset, scalers = prepare_datasets(
        X, y,
        val_split=config['val_split'],
        normalize=config['normalize'],
        seed=config['seed']
    )

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

    print(f"Training samples: {len(train_dataset):,}, Validation: {len(val_dataset):,}")

    # Create model
    input_dim = X.shape[1]
    output_dim = 2 if 'src' not in config['task'] else 1
    model = SGSModel(input_dim, output_dim, hidden_neurons=config['neurons']).to(device)

    # Print model architecture
    print_model_architecture(model, input_dim, output_dim, config['neurons'],
                            style=config['arch_style'])

    # Training setup
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    writer = SummaryWriter(log_dir=log_dir)

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0

    print(f"\nStarting training for {config['epochs']} epochs...")
    for epoch in range(1, config['epochs'] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)

        # Log metrics
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)

        # Print progress
        print(f"Epoch {epoch:3d}/{config['epochs']} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'scalers': scalers,
                'config': config
            }, save_dir / f"{config['task']}.pt")
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                print(f"Early stopping at epoch {epoch}")
                break

    writer.close()
    print(f"\nBest validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {save_dir}/{config['task']}.pt")

def main():
    parser = argparse.ArgumentParser(
        description='Train SGS models (use config file or command line)'
    )

    # Config file option
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')

    # Task selection
    parser.add_argument('--task', type=str,
                       choices=['fw16_2A', 'fw32_2A', 'fw16_2B', 'fw32_2B', 'src16', 'src32'],
                       help='Which model to train')

    # Training hyperparameters
    parser.add_argument('--epochs', type=int,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int,
                       help='Batch size')
    parser.add_argument('--learning-rate', '--lr', type=float,
                       help='Learning rate')
    parser.add_argument('--neurons', type=int,
                       help='Hidden layer size')
    parser.add_argument('--patience', type=int,
                       help='Early stopping patience')

    # Data options
    parser.add_argument('--val-split', type=float,
                       help='Validation split fraction')
    parser.add_argument('--normalize', action='store_true',
                       help='Normalize inputs and outputs')
    parser.add_argument('--seed', type=int,
                       help='Random seed')

    # Paths
    parser.add_argument('--data-dir', type=str,
                       help='Data directory')
    parser.add_argument('--save-dir', type=str,
                       help='Save directory')
    parser.add_argument('--log-dir', type=str,
                       help='Log directory')

    # Device and visualization
    parser.add_argument('--device', type=str,
                       choices=['auto', 'cpu', 'cuda', 'mps'],
                       help='Device to train on')
    parser.add_argument('--arch-style', type=str,
                       choices=['simple', 'detailed', 'ascii'],
                       help='Model architecture visualization style')

    args = parser.parse_args()

    # Load config from file (or use defaults)
    config = load_config(args.config)

    # Override with command-line arguments (if provided)
    arg_dict = vars(args)
    for key, value in arg_dict.items():
        if value is not None and key != 'config':
            # Convert hyphenated keys to underscored
            config_key = key.replace('-', '_')
            config[config_key] = value

    # Print final configuration
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION".center(60))
    print("="*60)
    for key, value in config.items():
        print(f"  {key:20s}: {value}")
    print("="*60 + "\n")

    # Train
    train_model(config)

if __name__ == '__main__':
    main()