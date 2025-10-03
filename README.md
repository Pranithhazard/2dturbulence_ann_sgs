# Neural Network-Based Subgrid-Scale Modeling for 2D Turbulence

[![DOI](https://img.shields.io/badge/DOI-10.1063%2F5.0153735-blue)](https://doi.org/10.1063/5.0153735)
[![Physics of Fluids](https://img.shields.io/badge/Physics%20of%20Fluids-35%2C%20075116-green)](https://pubs.aip.org/aip/pof/article/35/7/075116/2901753)

**A data-driven approach to model enstrophy transfers in large eddy simulation of forced two-dimensional turbulence**

*Aditya Sai Pranith Ayapilla & Yuji Hattori (服部裕司)*

Graduate School of Information Sciences & Institute of Fluid Science, Tohoku University

---

## Abstract

This repository contains the implementation of neural network-based subgrid-scale (SGS) closure models for two-dimensional turbulence, as presented in our Physics of Fluids paper. We present a novel physics-based shallow feed-forward neural network framework designed to model subgrid closure in forced two-dimensional turbulence with energy and enstrophy input at specific wavenumbers.

### Key Contributions

- **Novel Physics-Based Framework**: We train neural networks to learn the subgrid vorticity transport vector from resolved flow variables, incorporating the enstrophy cascade physics specific to 2D turbulence
- **Comprehensive Evaluation**: Both *a priori* and *a posteriori* tests across multiple filter widths and forcing scenarios
- **Diagnostic Capabilities**: Our framework enables deeper physical analysis of subgrid phenomena compared to black-box approaches
- **Stable LES**: Ad hoc procedures to enhance model generalizability and achieve stable large eddy simulations

### Physical Motivation

Two-dimensional turbulence exhibits unique characteristics compared to 3D turbulence:
- **Dual cascade**: Forward enstrophy cascade and inverse energy cascade
- **No vortex stretching**: Energy transfer mechanisms fundamentally different from 3D
- **Significant backscatter**: Nearly equal forward and backward enstrophy transfer

Our approach directly addresses these 2D-specific physics in the model design and training process.

---

## Repository Structure

```
2dturbulence_ann_sgs/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── train.py                        # Main training script
├── sgs_models.py                   # Model architecture and utilities
├── evaluate.py                     # Model evaluation script (optional)
├── demo_architecture.py            # Visualize model architecture
├── config/                         # Configuration files
│   └── training_config.txt         # Training parameters
├── notebooks/                      # Jupyter notebooks
│   └── quickstart_tutorial.ipynb   # Interactive tutorial
├── data/                           
│   └── raw/                        # DNS data (.dat files)
└── saved_models/                   # Trained model checkpoints
```

---

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Pranithhazard/2dturbulence_ann_sgs.git
cd 2dturbulence_ann_sgs

# Install dependencies
pip install -r requirements.txt
```

### Train a Model

```bash
# Using command line
python train.py --task fw16_2B --epochs 100 --batch-size 256 --neurons 50

# Using configuration file
python train.py --config config/training_config.txt

# Quick test (5 epochs)
python train.py --task fw16_2B --epochs 5 --arch-style ascii
```

### Evaluate a Model

```bash
python evaluate.py --checkpoint saved_models/fw16_2B.pt
```

---

## Training Tasks

We provide six different training configurations based on our DNS simulations:

| Task | Description | Filter Width | Input Features | Output |
|------|-------------|--------------|----------------|--------|
| `fw16_2A` | Basic stress model | Δ = 16 | 6 features | 2 stress components |
| `fw16_2B` | Extended stress model | Δ = 16 | 15 features | 2 stress components |
| `fw32_2A` | Basic stress model | Δ = 32 | 6 features | 2 stress components |
| `fw32_2B` | Extended stress model | Δ = 32 | 15 features | 2 stress components |
| `src16` | Source term model | Δ = 16 | 16 features | 1 source term |
| `src32` | Source term model | Δ = 32 | 16 features | 1 source term |

### Test Cases

Our models are trained and evaluated on three forced 2D turbulence scenarios:

- **H4096S**: Hyperviscous, small-scale forcing (k_f = 29)
- **N4096L**: Newtonian viscosity, large-scale forcing (k_f = 3)
- **N4096LD**: Newtonian viscosity, large-scale forcing with drag (k_f = 3)

---

## Model Architecture

### Sigma Framework (Our Novel Approach)

Learns subgrid vorticity transport vector **σ** from resolved flow variables:

```
Input: {∇ω̄, ∇v̄} → Neural Network → Output: σ (vorticity transport)
```

**Advantages:**
- Enables computation of enstrophy flux: Z = σ · ∇ω̄
- Allows physical diagnosis of model behavior
- Respects 2D turbulence physics (enstrophy cascade)

### Model Details

- **Architecture**: 2-layer MLP (Multi-Layer Perceptron)
- **Hidden layers**: 2 layers with 50 neurons each
- **Activation**: ReLU
- **Output**: 2 components (stress) or 1 component (source)
- **Initialization**: Xavier/Glorot uniform

```
Input(n) → Dense(50, ReLU) → Dense(50, ReLU) → Output(m)
```

---

## Configuration File

Create `config/training_config.txt`:

```txt
# Training Configuration

# Task selection
task = fw16_2B

# Training hyperparameters
epochs = 100
batch_size = 256
learning_rate = 0.001
neurons = 50
patience = 20

# Data parameters
val_split = 0.1
normalize = True
seed = 42

# Hardware
device = auto

# Visualization
arch_style = ascii

# Paths
data_dir = data/raw
save_dir = saved_models
log_dir = logs
```

---

## Usage Examples

### Basic Training

```bash
# Train with default settings
python train.py --task fw16_2B --epochs 100

# Train with GPU
python train.py --task fw16_2B --device cuda

# Train with custom parameters
python train.py --task fw32_2A --epochs 200 --batch-size 512 --lr 0.0005
```

### Using Config Files

```bash
# Use config file
python train.py --config config/training_config.txt

# Override specific parameters
python train.py --config config/training_config.txt --epochs 50 --device mps
```

### Model Architecture Visualization

```bash
# See all visualization styles
python demo_architecture.py

# Train with specific style
python train.py --task fw16_2B --arch-style detailed  # Layer-by-layer
python train.py --task fw16_2B --arch-style ascii     # Visual diagram
python train.py --task fw16_2B --arch-style simple    # Compact
```

### Batch Training

```bash
# Train all tasks
for TASK in fw16_2A fw16_2B fw32_2A fw32_2B src16 src32; do
    python train.py --task $TASK --config config/training_config.txt
done
```

---

## Results & Performance

### *A Priori* Performance

Our Sigma1 framework achieves:
- **High correlation** with DNS-filtered quantities (>0.9 for lower filter widths)
- **Accurate enstrophy flux prediction** for Δ = 16
- **Comparable to algebraic models** (tensor eddy viscosity) in correlation

### *A Posteriori* Performance

- **Stable LES** for lower filter widths without modification
- **Energy spectrum** accurately reproduced in inertial range
- **Ad hoc stabilization** required for higher filter widths

### Key Findings

1. **Lower filter widths (Δ = 16)**: Models perform well without modification
2. **Higher filter widths (Δ = 32)**: Require ad hoc clipping for stability
3. **Forcing modification**: Adjusting subgrid forcing (not enstrophy flux) yields best stability
4. **Backscatter**: Nearly equal forward and backward enstrophy transfer observed

---

## Data Format

### Input Data

Place DNS data files in `data/raw/`:

```
data/raw/
├── upd2_n4096l_fw16_PartialTrainData_sig1.dat
├── upd2_n4096l_fw16_PartialTrainData_sig2.dat
├── upd2_n4096l_fw32_PartialTrainData_sig1.dat
├── upd2_n4096l_fw32_PartialTrainData_sig2.dat
├── upd_n4096l_fw16_PartialTrainData_sourceterm.dat
└── upd_n4096l_fw32_PartialTrainData_sourceterm.dat
```

**Format**: Whitespace-delimited, no header

### Output

Models save to `saved_models/`:
- `{task}.pt`: PyTorch model checkpoint
- `{task}.pt.meta.json`: Metadata (config, scalers, etc.)

Logs save to `logs/{task}/`: TensorBoard event files

---

## Jupyter Notebook Tutorial

Interactive tutorial available in `notebooks/quickstart_tutorial.ipynb`:

1. Load and explore DNS data
2. Prepare datasets with normalization
3. Create and visualize model architecture
4. Train with early stopping
5. Evaluate performance metrics
6. Visualize predictions vs. ground truth
7. Save and load trained models

```bash
jupyter notebook notebooks/quickstart_tutorial.ipynb
```

---

## Advanced Features

### TensorBoard Monitoring

```bash
# Start TensorBoard
tensorboard --logdir=logs

# Open browser to http://localhost:6006
```

### Model Evaluation

```bash
# Evaluate on validation set
python evaluate.py --checkpoint saved_models/fw16_2B.pt

# Output:
# - RMSE, MAE, R² metrics
# - Per-output performance
# - Model configuration
```

### Jupytext Integration

Maintain notebooks in both `.ipynb` and `.py` formats:

```bash
# Install jupytext
pip install jupytext

# Pair notebook with .py file
jupytext --set-formats ipynb,py:percent notebooks/quickstart_tutorial.ipynb

# Sync changes
jupytext --sync notebooks/quickstart_tutorial.ipynb
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{ayapilla2023datadriven,
  title={A data-driven approach to model enstrophy transfers in large eddy simulation of forced two-dimensional turbulence},
  author={Ayapilla, Aditya Sai Pranith and Hattori, Yuji},
  journal={Physics of Fluids},
  volume={35},
  number={7},
  pages={075116},
  year={2023},
  publisher={AIP Publishing},
  doi={10.1063/5.0153735}
}
```

---

## Key Research Findings

### Novel Contributions

1. **Physics-informed framework**: First application of vorticity transport learning to forced 2D turbulence
2. **Enstrophy cascade modeling**: Direct incorporation of 2D turbulence physics
3. **Diagnostic capabilities**: Framework enables detailed physical analysis unlike black-box models
4. **Forcing scenarios**: Comprehensive evaluation across multiple forcing configurations

### Insights

- **Backscatter prevalence**: ~50% of enstrophy flux is backward transfer
- **Stabilization strategy**: Modifying subgrid forcing more effective than eliminating backscatter
- **Filter width dependence**: Model performance degrades with increasing filter width
- **Training requirements**: ~500,000 samples spanning multiple time snapshots

---

## Technical Details

### Neural Network Training

- **Optimizer**: Adam (β₁=0.9, β₂=0.999)
- **Learning rate**: 0.001
- **Batch size**: 256
- **Early stopping**: Patience = 20 epochs
- **Validation split**: 10%
- **Normalization**: Standardization (zero mean, unit variance)

### Computational Requirements

- **Training time**: ~5-15 minutes per model (CPU)
- **GPU acceleration**: Compatible with CUDA and Apple Silicon (MPS)
- **Memory**: ~2-4 GB for training
- **Data size**: ~500 MB for all DNS files

---

## Troubleshooting

### Common Issues

**Issue**: `FileNotFoundError: data/raw/...`
- **Solution**: Ensure DNS data files are in `data/raw/` directory

**Issue**: Training loss not decreasing
- **Solution**: Check learning rate, try different initialization, verify data normalization

**Issue**: Model unstable in LES
- **Solution**: Use ad hoc stabilization (set in config), reduce filter width

**Issue**: GPU out of memory
- **Solution**: Reduce batch size: `--batch-size 128`

### Getting Help

- **Issues**: [GitHub Issues](https://github.com/Pranithhazard/2dturbulence_ann_sgs/issues)
- **Email**: ayapilla.aditya.sai.pranith.t6@dc.tohoku.ac.jp
- **Paper**: [Physics of Fluids 35, 075116](https://doi.org/10.1063/5.0153735)

---

## Future Directions

1. **Functional models**: Learn model coefficients instead of full closure
2. **Inverse cascade**: Incorporate inverse energy cascade physics
3. **Generalization**: Transfer learning across different flow configurations
4. **Physical constraints**: Embed conservation laws and symmetries

---

## License

MIT License - See LICENSE file for details

---

## Acknowledgments

This research was conducted at:
- Graduate School of Information Sciences, Tohoku University
- Institute of Fluid Science, Tohoku University

**Funding**: [Add funding information if applicable]

---

## Project Status

- **Current Version**: 1.0.0
- **Last Updated**: January 2025
- **Status**: Active development

For the latest updates and development progress, visit the [GitHub repository](https://github.com/Pranithhazard/2dturbulence_ann_sgs).

---

**Contact**: Aditya Sai Pranith Ayapilla | [GitHub](https://github.com/Pranithhazard) | [Research Page](https://sites.google.com/view/adityasaipranithayapilla/)