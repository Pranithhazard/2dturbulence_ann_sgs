"""
Evaluate a trained SGS model on validation data.

Usage:
    python evaluate.py --checkpoint saved_models/fw16_2B.pt
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sgs_models import (
    load_task_data,
    prepare_datasets,
    SGSModel,
    get_device,
    denormalize_predictions
)

def evaluate_model(checkpoint_path: Path, data_dir: Path = Path("data/raw")):
    """Evaluate a trained model and print metrics."""

    # Load checkpoint
    device = get_device('auto')
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint['config']
    task = config['task']

    print(f"Evaluating model: {task}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}\n")

    # Load data
    print("Loading data...")
    X, y = load_task_data(task, data_dir=data_dir)

    # Get dimensions from data
    input_dim = X.shape[1]
    output_dim = 2 if 'src' not in task else 1

    # Prepare validation set (same split as training)
    _, val_dataset, scalers = prepare_datasets(
        X, y,
        val_split=config.get('val_split', 0.1),
        normalize=config.get('normalize', True),
        seed=config.get('seed', 42)
    )

    val_loader = DataLoader(val_dataset, batch_size=1024, shuffle=False)
    print(f"Validation samples: {len(val_dataset):,}\n")

    # Recreate and load model
    neurons = config.get('neurons', 50)
    model = SGSModel(input_dim, output_dim, hidden_neurons=neurons).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Evaluate
    print("Computing predictions...")
    criterion = nn.MSELoss()
    all_predictions = []
    all_targets = []
    total_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item() * X_batch.size(0)

            all_predictions.append(y_pred.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())

    predictions = np.vstack(all_predictions)
    targets = np.vstack(all_targets)

    # Compute metrics in normalized space
    val_loss = total_loss / len(val_dataset)
    print(f"\nNormalized space metrics:")
    print(f"  MSE: {val_loss:.6e}")

    # Denormalize and compute original-scale metrics
    predictions_orig = denormalize_predictions(predictions, checkpoint['scalers'])
    targets_orig = denormalize_predictions(targets, checkpoint['scalers'])

    mse = np.mean((predictions_orig - targets_orig) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions_orig - targets_orig))

    # R² score
    ss_res = np.sum((targets_orig - predictions_orig) ** 2)
    ss_tot = np.sum((targets_orig - targets_orig.mean(axis=0)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print(f"\nOriginal scale metrics:")
    print(f"  RMSE: {rmse:.6e}")
    print(f"  MAE:  {mae:.6e}")
    print(f"  R²:   {r2:.6f}")

    # Per-output metrics
    if output_dim > 1:
        print(f"\nPer-output metrics (RMSE):")
        for i in range(output_dim):
            output_rmse = np.sqrt(np.mean((predictions_orig[:, i] - targets_orig[:, i]) ** 2))
            print(f"  Output {i}: {output_rmse:.6e}")

    # Model info
    print(f"\nModel configuration:")
    print(f"  Task: {task}")
    print(f"  Architecture: {input_dim} → {neurons} → {neurons} → {output_dim}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    if 'epochs_trained' in checkpoint['config']:
        print(f"  Epochs trained: {checkpoint['config']['epochs_trained']}")
    if 'best_val_loss' in checkpoint['config']:
        print(f"  Best val loss: {checkpoint['config']['best_val_loss']:.6e}")

    return {
        'val_loss': val_loss,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'predictions': predictions_orig,
        'targets': targets_orig
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate trained SGS model')

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pt file)')
    parser.add_argument('--data-dir', type=str, default='data/raw',
                       help='Directory containing data files')

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return

    evaluate_model(checkpoint_path, data_dir=Path(args.data_dir))

if __name__ == '__main__':
    main()