# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # SGS Modeling for 2D Turbulence - Quick Start Tutorial
#
# This notebook shows you how to train neural network models for subgrid-scale (SGS) stress prediction in 2D turbulence simulations.
#
# ## What You'll Learn
# 1. Load turbulence data from DNS simulations
# 2. Train a simple neural network model
# 3. Evaluate model performance
# 4. Visualize results
#
# ## Background
# We're training MLPs to predict SGS stresses from filtered velocity fields. The models learn the relationship between resolved-scale flow features and unresolved subgrid contributions.

# %% [markdown]
# ## Setup

# %%
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

# Import our SGS modeling functions
from sgs_models import (
    load_task_data,
    prepare_datasets,
    SGSModel,
    get_device,
    set_seed,
    denormalize_predictions
)

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"NumPy: {np.__version__}")

# %% [markdown]
# ## 1. Load and Explore Data
#
# We have 6 different training tasks:
# - **fw16_2A, fw32_2A**: Stress models with 6 inputs (basic features)
# - **fw16_2B, fw32_2B**: Stress models with 15 inputs (extended features)
# - **src16, src32**: Source term models
#
# Let's start with `fw16_2B` (filter width 16, model 2B)

# %%
# Configuration
TASK = 'fw16_2B'
DATA_DIR = Path('../data/raw')
SEED = 42
DEVICE = get_device('auto')  # Use 'cpu', 'cuda', or 'mps'

print(f"Task: {TASK}")
print(f"Device: {DEVICE}")

# Set random seed for reproducibility
set_seed(SEED)

# %%
# Load data
print("Loading data...")
X, y = load_task_data(TASK, data_dir=DATA_DIR)

print(f"\nData shapes:")
print(f"  X (inputs):  {X.shape}  [{X.dtype}]")
print(f"  y (targets): {y.shape}  [{y.dtype}]")
print(f"\nData statistics:")
print(f"  X range: [{X.min():.3e}, {X.max():.3e}]")
print(f"  y range: [{y.min():.3e}, {y.max():.3e}]")

# %%
# Visualize data distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Input features (show first 4)
axes[0].hist(X[:, :4], bins=50, alpha=0.6, label=[f'Feature {i}' for i in range(4)])
axes[0].set_xlabel('Value')
axes[0].set_ylabel('Count')
axes[0].set_title('Input Feature Distributions (first 4)')
axes[0].legend()
axes[0].set_yscale('log')

# Target values
for i in range(y.shape[1]):
    axes[1].hist(y[:, i], bins=50, alpha=0.6, label=f'Output {i}')
axes[1].set_xlabel('Value')
axes[1].set_ylabel('Count')
axes[1].set_title('Target Distributions')
axes[1].legend()
axes[1].set_yscale('log')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Prepare Datasets
#
# Split data into training and validation sets, and normalize.

# %%
# Prepare datasets
train_dataset, val_dataset, scalers = prepare_datasets(
    X, y,
    val_split=0.1,
    normalize=True,
    seed=SEED
)

print(f"Training samples:   {len(train_dataset):,}")
print(f"Validation samples: {len(val_dataset):,}")
print(f"Normalization:      {scalers['normalized']}")

# Create data loaders
BATCH_SIZE = 512
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"\nBatches per epoch: {len(train_loader)}")

# %% [markdown]
# ## 3. Create Model
#
# Simple 2-layer MLP architecture:
# ```
# Input → Dense(neurons, ReLU) → Dense(neurons, ReLU) → Output
# ```

# %%
# Model configuration
input_dim = X.shape[1]
output_dim = y.shape[1]
hidden_neurons = 50

# Create model
model = SGSModel(input_dim, output_dim, hidden_neurons=hidden_neurons).to(DEVICE)

# Model info
print(f"Model Architecture:")
print(f"  Input:  {input_dim} features")
print(f"  Hidden: {hidden_neurons} neurons × 2 layers")
print(f"  Output: {output_dim} values")
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"\n{model}")

# %% [markdown]
# ## 4. Train Model
#
# Training loop with early stopping.

# %%
# Training configuration
EPOCHS = 50  # Use 100+ for final training
LEARNING_RATE = 0.001
PATIENCE = 10

# Setup training
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Track history
history = {'train_loss': [], 'val_loss': []}
best_val_loss = float('inf')
patience_counter = 0

# %%
# Training loop
print("Training...\n")

for epoch in range(1, EPOCHS + 1):
    # Training phase
    model.train()
    train_loss = 0.0
    
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        
        # Forward pass
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * X_batch.size(0)
    
    train_loss /= len(train_dataset)
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            val_loss += loss.item() * X_batch.size(0)
    
    val_loss /= len(val_dataset)
    
    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    
    # Print progress
    print(f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        # Save best model
        best_model_state = model.state_dict().copy()
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

# Load best model
model.load_state_dict(best_model_state)
print(f"\nBest validation loss: {best_val_loss:.6f}")

# %% [markdown]
# ## 5. Visualize Training

# %%
# Plot training curves
plt.figure(figsize=(10, 5))

plt.plot(history['train_loss'], label='Training Loss', linewidth=2)
plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12)
plt.title('Training Progress', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.yscale('log')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Evaluate Model
#
# Check predictions on validation set.

# %%
# Get predictions on validation set
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for X_batch, y_batch in val_loader:
        X_batch = X_batch.to(DEVICE)
        y_pred = model(X_batch)
        
        all_predictions.append(y_pred.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

predictions = np.vstack(all_predictions)
targets = np.vstack(all_targets)

# Denormalize to original scale
predictions_orig = denormalize_predictions(predictions, scalers)
targets_orig = denormalize_predictions(targets, scalers)

print(f"Prediction shape: {predictions_orig.shape}")

# %%
# Calculate metrics
mse = np.mean((predictions_orig - targets_orig) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(predictions_orig - targets_orig))
r2 = 1 - (np.sum((targets_orig - predictions_orig) ** 2) / 
          np.sum((targets_orig - targets_orig.mean(axis=0)) ** 2))

print("\nPerformance Metrics (Original Scale):")
print(f"  RMSE: {rmse:.6e}")
print(f"  MAE:  {mae:.6e}")
print(f"  R²:   {r2:.6f}")

# %%
# Scatter plots: Predicted vs True
fig, axes = plt.subplots(1, output_dim, figsize=(6 * output_dim, 5))
if output_dim == 1:
    axes = [axes]

for i in range(output_dim):
    ax = axes[i]
    
    # Sample for visualization (too many points)
    sample_idx = np.random.choice(len(predictions_orig), size=min(5000, len(predictions_orig)), replace=False)
    
    ax.scatter(targets_orig[sample_idx, i], predictions_orig[sample_idx, i], 
               alpha=0.3, s=1)
    
    # Perfect prediction line
    lim_min = min(targets_orig[:, i].min(), predictions_orig[:, i].min())
    lim_max = max(targets_orig[:, i].max(), predictions_orig[:, i].max())
    ax.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', linewidth=2, label='Perfect prediction')
    
    ax.set_xlabel(f'True Value (Output {i})', fontsize=11)
    ax.set_ylabel(f'Predicted Value (Output {i})', fontsize=11)
    ax.set_title(f'Predictions vs Truth - Output {i}', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Error distribution
errors = predictions_orig - targets_orig

fig, axes = plt.subplots(1, output_dim, figsize=(6 * output_dim, 4))
if output_dim == 1:
    axes = [axes]

for i in range(output_dim):
    axes[i].hist(errors[:, i], bins=100, alpha=0.7, edgecolor='black')
    axes[i].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero error')
    axes[i].set_xlabel(f'Prediction Error (Output {i})', fontsize=11)
    axes[i].set_ylabel('Count', fontsize=11)
    axes[i].set_title(f'Error Distribution - Output {i}', fontsize=12)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Save Model

# %%
# Save model checkpoint
save_dir = Path('../saved_models')
save_dir.mkdir(exist_ok=True)

checkpoint = {
    'model_state_dict': model.state_dict(),
    'config': {
        'task': TASK,
        'input_dim': input_dim,
        'output_dim': output_dim,
        'neurons': hidden_neurons,
        'epochs_trained': len(history['train_loss']),
        'best_val_loss': best_val_loss
    },
    'scalers': scalers,
    'history': history
}

save_path = save_dir / f'{TASK}_notebook.pt'
torch.save(checkpoint, save_path)
print(f"Model saved to: {save_path}")

# %% [markdown]
# ## 8. Load and Test Saved Model

# %%
# Load the saved model
checkpoint = torch.load(save_path, map_location=DEVICE)

# Recreate model
loaded_model = SGSModel(
    checkpoint['config']['input_dim'],
    checkpoint['config']['output_dim'],
    hidden_neurons=checkpoint['config']['neurons']
).to(DEVICE)

# Load weights
loaded_model.load_state_dict(checkpoint['model_state_dict'])
loaded_model.eval()

print("Model loaded successfully!")
print(f"Configuration: {checkpoint['config']}")

# %%
# Test loaded model on a few samples
test_samples = 5
X_test = val_dataset.X[:test_samples].to(DEVICE)
y_test = val_dataset.y[:test_samples]

with torch.no_grad():
    y_pred_test = loaded_model(X_test).cpu().numpy()

# Denormalize
y_test_orig = denormalize_predictions(y_test.numpy(), checkpoint['scalers'])
y_pred_test_orig = denormalize_predictions(y_pred_test, checkpoint['scalers'])

print("\nTest Predictions (Original Scale):\n")
for i in range(test_samples):
    print(f"Sample {i+1}:")
    print(f"  True:      {y_test_orig[i]}")
    print(f"  Predicted: {y_pred_test_orig[i]}")
    print(f"  Error:     {y_pred_test_orig[i] - y_test_orig[i]}")
    print()

# %% [markdown]
# ## 9. Compare Different Tasks
#
# You can easily train models for different tasks by changing the `TASK` variable at the beginning.

# %%
# Summary of available tasks
tasks_info = {
    'fw16_2A': 'Filter width 16, 6 inputs (basic features)',
    'fw16_2B': 'Filter width 16, 15 inputs (extended features)',
    'fw32_2A': 'Filter width 32, 6 inputs (basic features)',
    'fw32_2B': 'Filter width 32, 15 inputs (extended features)',
    'src16': 'Source term model, filter width 16',
    'src32': 'Source term model, filter width 32'
}

print("Available Tasks:\n")
for task, description in tasks_info.items():
    print(f"  {task:10s} - {description}")

# %% [markdown]
# ## Summary & Next Steps
#
# ### What We Did
# 1. ✅ Loaded turbulence data from DNS simulations
# 2. ✅ Preprocessed and normalized the data
# 3. ✅ Built a simple 2-layer MLP model
# 4. ✅ Trained with early stopping
# 5. ✅ Evaluated performance metrics
# 6. ✅ Visualized predictions and errors
# 7. ✅ Saved and loaded the trained model
#
# ### Next Steps
#
# 1. **Try different tasks**: Change `TASK` to train other models
# 2. **Tune hyperparameters**: Adjust learning rate, batch size, neurons
# 3. **Longer training**: Increase `EPOCHS` to 100-200 for better results
# 4. **Compare models**: Train Model 2A vs 2B and see performance differences
# 5. **A posteriori testing**: Use trained models in actual LES simulations
#
# ### Using the Command-Line Script
#
# For production training, use `train.py`:
# ```bash
# python train.py --task fw16_2B --epochs 100 --batch-size 256 --lr 0.001 --neurons 50
# ```
#
# This provides:
# - TensorBoard logging
# - Better progress tracking
# - Easier hyperparameter management
#
# ### Resources
#
# - **README.md**: Full documentation
# - **sgs_models.py**: All model and data handling code
# - **train.py**: Command-line training script
#
# ### Questions?
#
# Check the repository README or open an issue on GitHub!
