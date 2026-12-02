# Anti-Money Laundering Detection with Graph Neural Networks

Final-year B.Tech project at SVNIT Surat, carried out under the guidance of Dr. Sankita J. Patel (Head, Department of CSE).

This project detects money laundering accounts in the IBM AML transaction dataset (HI-Small / HI-Large). It models the data as a transaction graph and treats detection as node classification. Laundering accounts are a very small fraction of the nodes, so most of the work is in handling the class imbalance.

## Approach

1. **Graph construction.** Accounts become nodes and transactions become edges, built from `HI-Small_Trans.csv` / `HI-Large_Trans.csv`. Preprocessed edge lists are written to `Datasets/Processed/IBM/{Small,Large}/Node/edge_list.csv`.
2. **Node features.** An autoencoder or VAE compresses each account's transaction features into a latent vector of 16, 32, 48 or 64 dimensions (`ae_32d.csv`, `vae_64d.csv`, ...).
3. **Models** (`models.py`):
   - GAT
   - GINE
   - RGCN
   - PNA

   Each model uses residual and BatchNorm blocks and an MLP classification head.
4. **Handling imbalance:**
   - stratified train/validation/test node splits;
   - focal loss with class-balanced weights;
   - early stopping on validation AUPRC (accuracy is misleading at this level of imbalance);
   - `updated_training.py` adds a stratified mini-batch sampler and optional SMOTE oversampling.
5. **Hyperparameter search** uses Optuna (`optuna_gnn_hpo.py`).

## Results

68 models were trained in a hyperparameter sweep on HI-Small: GAT (18 runs), PNA (18), RGCN (18) and GINE (14). The table below shows the best run of each architecture. All metrics are for the **laundering (positive) class**, because overall accuracy is meaningless at this level of imbalance.

| Model | Precision | Recall | F1 | AUPRC |
|---|---|---|---|---|
| GAT | 0.3447 | 0.0277 | 0.0513 | 0.0100 |
| GINE | 0.4023 | 0.0327 | 0.0605 | 0.0385 |
| PNA | 0.9099 | 0.3054 | 0.4573 | 0.2491 |
| **RGCN** | **0.9762** | **0.7600** | **0.8547** | **0.7432** |

RGCN learns a separate transformation for each edge (transaction) type, and it was the best model by a wide margin. GAT and GINE learnt the easy majority class early but recovered almost no laundering accounts. PNA's multiple aggregators gave it a better summary of each neighbourhood than either of them.

## Repository layout

| File | Purpose |
|---|---|
| `preprocessing_and_eda.ipynb`, `preprocessing*.ipynb`, `preprocessing_pipeline.py` | EDA, graph construction, feature encoding |
| `gnn_basics.ipynb` | GNN experiments and notes |
| `models.py` | GNN architectures |
| `training.py` | Full-graph training and evaluation |
| `updated_training.py` | Mini-batch training with imbalance-aware sampling |
| `optuna_gnn_hpo.py`, `run_optuna_hpo.sh` | Hyperparameter optimisation |
| `run_training.sh`, `run_updated_training.sh` | Example runs |
| `constants.py` | Paths and constants |

## Running

```bash
pip install -r requirements.txt   # PyTorch 2.5 + PyTorch Geometric 2.6 (CUDA 12.1 wheels)
# put the IBM AML CSVs under Datasets/, then run the preprocessing notebook/pipeline
python training.py --model_type GAT --autoencoder_type vae --latent_dim 32
```

`--model_type` accepts `GAT`, `GINE`, `PNA` or `RGCN`. Training reports these metrics, plus a confusion matrix:
- AUROC
- AUPRC
- F1
- precision
- recall

## Dataset

IBM Transactions for Anti Money Laundering (AML), from Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models* (NeurIPS 2023 Datasets and Benchmarks). It is available on Kaggle.
