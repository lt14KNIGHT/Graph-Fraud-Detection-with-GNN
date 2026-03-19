# Graph Fraud Detection with GNNs

Detects fraudulent Bitcoin transactions on the Elliptic dataset by modelling payment flows as a graph and comparing GraphSAGE / GAT against tabular baselines.

---

## Architecture

```mermaid
flowchart LR
    A[elliptic_txs_features.csv\n203K nodes · 165 features] --> D
    B[elliptic_txs_edgelist.csv\n234K directed edges] --> D
    C[elliptic_txs_classes.csv\nillicit / licit / unknown] --> D

    D[Data loading + merge\nmerge on txId · drop unknowns] --> E
    E[Graph construction\nnodes=txId · edges=payment flows] --> F
    F[Train / Val / Test split\n60 / 20 / 20 on labelled nodes] --> G & H & I

    G[Logistic Regression\nclass_weight=balanced] --> J
    H[XGBoost\nscale_pos_weight · 300 trees] --> J
    I[GraphSAGE / GAT\n3-layer · BatchNorm · dropout] --> J

    J[Evaluation\nAUC · F1 · Avg Precision] --> K & L
    K[pr_curve_comparison.png]
    L[metrics_summary.csv]
```

---

## How it works

1. Load all three Elliptic CSVs and merge on `txId`; drop `unknown`-labelled nodes from training.
2. Build a `torch_geometric.data.Data` object — nodes are transactions, edges are payment flows, node features are the 165 anonymised Elliptic columns (StandardScaler normalised).
3. Split labelled nodes 60/20/20 into train/val/test masks.
4. Train Logistic Regression and XGBoost on node features alone (no graph structure).
5. Train a 3-layer GraphSAGE (or GAT) with `CrossEntropyLoss` weighted by class imbalance; save the best checkpoint by val-F1.
6. Evaluate all three models on the test set — AUC, F1, Avg Precision, Precision-Recall curves.
7. Save `results/pr_curve_comparison.png` and `results/metrics_summary.csv`.

---

## Results

| Model | AUC | F1 | Avg Precision |
|---|---|---|---|
| Logistic Regression | 0.9729 | 0.6310 | 0.8081 |
| XGBoost | 0.9965 | 0.9497 | 0.9823 |
| GraphSAGE | 0.9810 | 0.7328 | 0.9173 |

> XGBoost leads because Elliptic's 165 features already include pre-aggregated neighbourhood statistics. GraphSAGE operates directly on raw graph topology without hand-engineered neighbourhood features, making it more generalisable to datasets where such features are unavailable.

---

## Setup

```bash
# 1. Create and activate conda environment (Windows / Miniconda)
conda create -n fraud_env python=3.10 -y
conda activate fraud_env

# 2. Install PyTorch (CUDA 11.8 — adjust for your GPU or use cpu)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. Install torch-geometric
pip install torch-geometric

# 4. Install remaining dependencies
pip install -r requirements.txt
```

---

## Get the data

Download from Kaggle (no competition join required):

```bash
pip install kaggle
# Place kaggle.json in C:\Users\<you>\.kaggle\
kaggle datasets download ellipticco/elliptic-data-set
tar -xf elliptic-data-set.zip
```

Or download manually: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

---

## How to run

Open `graph_fraud_detection_elliptic.ipynb` in VS Code and run all cells top to bottom.

To switch models, change one line in the GNN training cell:
```python
GNN_TYPE = 'GraphSAGE'   # or 'GAT'
```

---

## Example commands

**Run with GraphSAGE for 300 epochs (default):**
```python
GNN_TYPE = 'GraphSAGE'
EPOCHS   = 300
gnn_result = train_gnn(data)
```

**Run with GAT for more epochs:**
```python
GNN_TYPE = 'GAT'
EPOCHS   = 500
gnn_result = train_gnn(data)
```

**Check fraud rate on your split:**
```python
train_labels = data.y[data.train_mask]
print(f"Train fraud rate: {(train_labels == 1).float().mean()*100:.1f}%")
```

---
