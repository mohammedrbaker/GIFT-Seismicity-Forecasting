# Physics-Informed Heterogeneous Graph Transformer (GIFT) for Seismicity Rate Forecasting

This repository contains the official PyTorch implementation of the **Geodetically Informed Fault Transformer (GIFT)**, a physics-informed heterogeneous graph neural network for spatiotemporal seismicity rate forecasting. 

GIFT jointly encodes seismic catalog event histories and InSAR inter-seismic geodetic coupling maps within a fault-topology-aware graph structure. It uses three physically typed edge relations (temporal succession, static Coulomb stress transfer, and cross-zone structural coupling) to model stress transfer and strain accumulation across complex fault networks.

---

## Key Features

- **Multi-Modal Data Fusion:** Combines seismic catalog features (magnitude, depth, 30-day activity rate, b-value, inter-event time) with satellite InSAR inter-seismic coupling coefficients ($\phi$) and velocity gradients ($
abla\phi$).
- **Heterogeneous Graph Schema:** Encodes event nodes and segment nodes connected via temporal, Coulomb stress, and inter-segment cross-zone edges.
- **Causal Temporal Encoder:** Applies masked self-attention within fault-segment subgraphs to model irregular seismic event sequences while preserving strict temporal causality.
- **Physics-Informed Loss:** Combines Poisson Negative Log-Likelihood (NLL) with a Coulomb penalty loss that penalises physically implausible near-zero rates on geodetically locked fault segments ($\phi > 0.7$).
- **Cross-Regional Evaluation:** Validated across 5 diverse tectonic settings (Turkey, Chile, Japan, Indonesia, Philippines).

---

## Directory Layout

```
├── data/
│   ├── processed_catalogs/    # Cleaned seismic catalog CSVs and segment features
│   ├── insar_processed/       # InSAR inter-seismic coupling CSVs per region
│   └── splits/                # Chronological train/validation/test split indices
├── src/
│   ├── preprocessing/         # Catalog quality control, feature engineering & InSAR extraction
│   ├── graph_construction/    # Multi-relational graph builder & edge type builders
│   ├── models/
│   │   ├── gift/              # GIFT model (Causal Encoder, HGT layers, Poisson decoder)
│   │   └── baselines/         # Baseline models (LSTM, Static GCN+LSTM, SeismoQuakeGNN, GAT+LSTM)
│   ├── training/              # Loss functions, Optuna Bayesian tuning, and training loops
│   ├── evaluation/            # Metrics (F1, ROC-AUC, PR-AUC, NLL, BSS, Molchan)
│   ├── xai/                   # GNNExplainer attribution and SHAP feature importance
│   └── visualization/         # Spatial prediction maps and benchmark plotting scripts
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Prerequisites
- Python 3.9+
- CUDA-enabled GPU (recommended for graph training)

### 2. Setup Environment
```bash
git clone https://github.com/your-username/GIFT-Seismicity-Forecasting.git
cd GIFT-Seismicity-Forecasting

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## How to Run

### Step 1: Preprocessing & Graph Building
To construct the heterogeneous fault graph for a specific study region (e.g., `japan`):

```bash
python -m src.graph_construction.graph_builder --region japan
```

### Step 2: Training GIFT
To train the GIFT model on a constructed regional graph dataset:

```bash
python -m src.training.train --region japan --epochs 50 --batch_size 16 --learning_rate 0.001
```

To run Optuna hyperparameter optimization across all benchmark models:

```bash
python -m src.training.optuna_tuner --region japan --n_trials 30
```

To train all models (GIFT and baselines) across all five regions:

```bash
python -m src.training.run_all_training
```

### Step 3: Evaluation
To evaluate trained checkpoints and generate metrics (F1, ROC-AUC, Precision, Recall, NLL, BSS, Molchan):

```bash
python -m src.evaluation.run_evaluation
```

### Step 4: Explainability (XAI)
To generate GNNExplainer feature attribution plots for a target region:

```bash
python -m src.xai.gnn_explainer --region japan --node_idx 0
```

To run SHAP feature importance analysis:

```bash
python -m src.xai.gift_shap --region japan
```

### Step 5: Generate Forecast Maps
To plot spatial seismicity forecast maps for all five study regions:

```bash
python -m src.visualization.generate_all_seismicity_maps
```

---

## Citation

If you find this code or research useful in your work, please cite:

```bibtex
@article{GIFT2026,
  title={Physics-Informed Heterogeneous Graph Transformer Fusing InSAR and Seismic Catalogs for Seismicity Rate Forecasting},
  author={Authors},
  journal={Computers \& Geosciences},
  year={2026}
}
```
