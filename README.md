# BEDFSurv: Bidirectional Cross‑Omics Attention and Evolutionary Graph Dual‑Fusion for Cancer Survival Prediction

A deep learning framework for cancer survival prediction that integrates **RNA-Seq gene expression** and **miRNA expression** data through a graph neural network with cross-attention fusion and evolution strategies optimization.

## Overview

BEDFSurv predicts patient survival outcomes (C-index, AUC) by learning a joint representation of RNA-Seq and miRNA data. The model constructs sample-similarity graphs for each modality, fuses them with learnable weights optimized via Evolution Strategies (ES), and processes the fused graph through a GCN to produce survival risk scores.

### Key Features

- **Multi-modal fusion**: RNA-Seq + miRNA integration via Cross-Attention Fusion (CAF) module
- **Hybrid optimization**: Evolution Strategies for graph fusion weights + Adam for network parameters
- **Multi-head Self-Attention with SE blocks**: Adaptive feature encoding for high-dimensional omics data
- **GPU-accelerated graph construction**: Efficient batched similarity graph building on CUDA
- **Cython-accelerated metrics**: High-performance C-index, AUC, and risk matrix computations
- **Optuna hyperparameter tuning**: Automated search over 18 hyperparameters with TPE sampler
- **10-fold stratified cross-validation**: Robust evaluation with deterministic reproducibility

## Architecture

```
RNA-Seq ──→ MSA_SE ──→ ┐
                        ├──→ CAF ──→ GCN ──→ Cox Regression ──→ Risk Score
miRNA ───→ MSA_SE ──→ ┘
```

### Components

| Module | Description |
|--------|-------------|
| `MSA_SE` | Multi-head Self-Attention + Squeeze-and-Excitation for feature encoding |
| `CAF` | Cross-Attention Fusion with residual connections and adaptive gating |
| `Graph_Survival_Analysis` | Main model: graph construction → fusion → GCN → survival prediction |
| `ESOptimizer` | Evolution Strategies optimizer for graph fusion weight tuning |

## Repository Structure

```
BEDFSurv/
├── RNASeq_miRNA_FGCNSurv.py   # Main training script
├── neural_network.py           # Model architecture definition
├── es_optimizer.py             # Evolution Strategies optimizer
├── optuna_tuning.py            # Hyperparameter optimization with Optuna
├── setup.py                    # Cython extensions build configuration
├── environment.yml             # Conda environment specification
├── submit.sh                   # SLURM job submission script
├── best_params.csv             # Best hyperparameters from tuning
├── best_model.pth              # Trained model weights
├── survival_study.db           # Optuna study database
├── BRCA/                       # BRCA dataset
│   ├── clinical.csv            # Clinical outcomes (status, time)
│   ├── RNASeq.csv              # RNA-Seq gene expression matrix
│   └── miRNA.csv               # miRNA expression matrix
├── cython_utils/               # Cython-accelerated utilities
│   ├── metrics.pyx             # C-index calculation
│   ├── auc_utils.pyx           # AUC calculation
│   ├── risk_matrix.pyx         # Risk matrix construction
│   ├── similarity.pyx          # Similarity computations
│   ├── loss_utils.pyx          # Loss function utilities
│   └── normalization.pyx       # Normalization utilities
└── Cox_Result_lr5e-05/         # Training logs and results
    ├── Cox_Train/
    └── Cox_Val/
```

## Installation

### Prerequisites

- Python 3.9+
- CUDA 11.1+ (for GPU acceleration)
- C++ compiler (for Cython extensions)

### Option 1: Conda Environment (Recommended)

```bash
conda env create -f environment.yml
conda activate survival_analysis
```

### Option 2: Manual Installation

```bash
# Install PyTorch with CUDA
pip install torch==1.9.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html

# Install dependencies
pip install numpy pandas scikit-learn scipy matplotlib seaborn
pip install optuna lifelines cython

# Build Cython extensions
python setup.py build_ext --inplace
```

## Usage

### Data Format

Place your data in the `BRCA/` directory (or update the path in scripts):

- **clinical.csv**: Columns `[status, time]` — status (1=event, 0=censored), time (survival time)
- **RNASeq.csv**: Rows = samples, Columns = genes (expression values)
- **miRNA.csv**: Rows = samples, Columns = miRNAs (expression values)

All three files must have the same number of rows (matched samples).

### Training

Run the main training script:

```bash
python RNASeq_miRNA_FGCNSurv.py
```

The script performs 10-fold stratified cross-validation with the following configuration:
- 100 iterations per fold
- Hybrid ES + Adam optimization
- ReduceLROnPlateau learning rate scheduling
- Results logged to `Cox_Result_lr5e-05/Cox_Val/`

### Hyperparameter Tuning

```bash
python optuna_tuning.py
```

This runs Optuna's TPE sampler over 18 hyperparameters including:
- Learning rates (per component group)
- Model architecture (dimension, heads, reductions)
- ES optimizer parameters (population size, sigma, elite ratio)
- Graph construction parameters (k-neighbors, scale factors)

Results are stored in `survival_study.db` (SQLite) for persistence across runs.

### HPC Cluster

Submit to SLURM:

```bash
sbatch submit.sh
```

## Performance Metrics

- **C-index (Concordance Index)**: Measures the discriminatory power of the survival model (higher is better, 1.0 = perfect)
- **AUC (Area Under the Curve)**: Time-dependent ROC AUC for survival prediction
- Both metrics computed via Cython-accelerated implementations for efficiency

## Best Hyperparameters

The file `best_params.csv` contains the best configuration found during tuning. Key parameters:

| Parameter | Value | Description |
|-----------|-------|-------------|
| dim | 150 | Embedding dimension |
| RNASeq_num_heads | 8 | RNA-Seq attention heads |
| miRNA_num_heads | 4 | miRNA attention heads |
| caf_num_heads | 8 | Cross-attention fusion heads |
| k | 12 | Graph k-nearest neighbors |
| population_size | 82 | ES population size |

## Technical Details

### Graph Construction

For each modality, a similarity graph is built:
1. Row-normalize features
2. Compute pairwise cosine distance matrix
3. Scale by median distance and apply exponential kernel
4. Retain top-k neighbors per node
5. Normalize via D^{-1/2} W D^{-1/2}

### Cross-Attention Fusion (CAF)

The CAF module fuses RNA-Seq and miRNA features through:
- Bidirectional cross-attention with residual connections
- Adaptive gating mechanism with learnable fusion weights
- Batch normalization and dropout for regularization

### Evolution Strategies Optimization

Graph fusion weights (`gene_weight`, `mirna_weight`) are optimized via ES:
- Population-based search with elite selection
- Ranking-weighted gradient estimation
- Adaptive sigma and learning rate decay

## Dependencies

- PyTorch ≥ 1.9.0
- CUDA Toolkit 11.1+
- Cython
- NumPy, SciPy, Pandas
- scikit-learn
- Optuna
- lifelines
- Matplotlib, Seaborn

## License

This project is for research purposes. Please cite appropriately if used in academic work.

## Citation

If you use this code in your research, please consider citing the corresponding paper (to be added).
