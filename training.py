"""
Full-Graph GNN Training for Anti-Money Laundering Detection

This script implements a complete full-graph training pipeline that correctly:
1. Loads transaction graph structure from HI-Small/Large_Trans.csv
2. Loads node features from ae_Xd.csv or vae_Xd.csv
3. Combines them into a single PyTorch Geometric Data object
4. Trains GAT/GINE/PNA/RGCN models with Focal Loss
5. Uses proper early stopping and model checkpointing

Critical fixes:
- Correct CSV column handling with validation
- Proper PNA degree histogram calculation
- Model-specific forward pass handling
- Robust error checking and validation

Memory optimizations:
- Loads only required columns from transaction CSV (3 cols instead of 140+)
- Deletes transaction DataFrame after edge tensor creation
- Memory usage logging at key checkpoints

Dependencies:
- Requires psutil for memory monitoring: pip install psutil
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.utils import degree
from torch_geometric.nn import (
    GATConv,
    GINConv,
    RGCNConv,
    PNAConv,
    global_add_pool,
    global_mean_pool
)

import pandas as pd
import numpy as np
import copy
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

import argparse
import os
import sys
import time
from datetime import datetime
import psutil
import gc


# =============================================================================
# Memory Monitoring Utilities
# =============================================================================

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # Convert to MB

def print_memory_usage(label=""):
    """Print current memory usage with optional label"""
    mem_mb = get_memory_usage()
    print(f"  [MEMORY] {label}: {mem_mb:.2f} MB ({mem_mb/1024:.2f} GB)", flush=True)
    return mem_mb


# =============================================================================
# Focal Loss Implementation
# =============================================================================

class FocalLoss(nn.Module):
    """
    Standard Focal Loss for addressing class imbalance.

    Focal Loss: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    where:
        - p_t is the model's estimated probability for the correct class
        - α_t is the class weight for the true class
        - γ (gamma) is the focusing parameter (reduces loss for well-classified examples)

    Args:
        alpha (torch.Tensor, float, or None):
            - If torch.Tensor (shape: num_classes): Per-class weights (from compute_class_weight)
            - If float in [0, 1]: Weight for positive class (for Optuna tuning)
            - If None: No class weighting (equal weights)
        gamma (float): Focusing parameter γ >= 0. Default: 2.0
                      gamma=0 reduces to standard cross-entropy.

    Reference: "Focal Loss for Dense Object Detection" (Lin et al., 2017)

    Optuna-friendly: Both alpha and gamma can be tuned as hyperparameters.
    """

    def __init__(self, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.gamma = gamma

        # Handle alpha (class weights)
        if alpha is not None:
            if isinstance(alpha, (float, int)):
                # Single value: assume binary classification, alpha for class 1
                # This is the format Optuna will use: suggest_float('alpha', 0.1, 0.9)
                self.alpha = torch.tensor([1.0 - alpha, alpha])
            else:
                # Tensor: use as-is (from compute_class_weight)
                self.alpha = alpha if isinstance(alpha, torch.Tensor) else torch.tensor(alpha)
        else:
            self.alpha = None

    def forward(self, logits, targets):
        """
        Args:
            logits: Raw model outputs (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)

        Returns:
            Focal loss value (scalar)
        """
        # Get softmax probabilities
        probs = F.softmax(logits, dim=1)

        # Get log probabilities for numerical stability
        log_probs = F.log_softmax(logits, dim=1)

        # Gather the log probability and probability of the correct class
        # targets.unsqueeze(1) -> (batch_size, 1)
        # gather extracts values at indices specified by targets
        targets_one_hot = targets.unsqueeze(1)
        log_pt = log_probs.gather(1, targets_one_hot).squeeze(1)  # (batch_size,)
        pt = probs.gather(1, targets_one_hot).squeeze(1)  # (batch_size,)

        # Compute focal weight: (1 - pt)^gamma
        focal_weight = (1 - pt) ** self.gamma

        # Apply class weights (alpha_t)
        if self.alpha is not None:
            if self.alpha.device != logits.device:
                self.alpha = self.alpha.to(logits.device)

            # Get alpha for each sample based on its true class
            alpha_t = self.alpha.gather(0, targets)  # (batch_size,)
            focal_weight = alpha_t * focal_weight

        # Compute focal loss: -alpha_t * (1 - pt)^gamma * log(pt)
        focal_loss = -focal_weight * log_pt

        # Return mean loss
        return focal_loss.mean()


# =============================================================================
# Early Stopping Implementation
# =============================================================================

class EarlyStopping:
    """
    Early stops the training if validation AUPRC doesn't improve after a given patience.
    Saves the best model checkpoint.
    """

    def __init__(self, patience=20, mode='max', delta=0.0001, save_path='best_model.pth', verbose=True):
        """
        Args:
            patience (int): How many epochs to wait after last improvement
            mode (str): 'max' for metrics to maximize (AUPRC, F1), 'min' for loss
            delta (float): Minimum change to qualify as improvement
            save_path (str): Path to save best model checkpoint
            verbose (bool): Print status messages
        """
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.save_path = save_path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

        if self.mode == 'max':
            self.val_score = -np.inf
        else:
            self.val_score = np.inf

    def __call__(self, val_metric, model, epoch):
        """
        Args:
            val_metric: Current validation metric value
            model: Model to checkpoint
            epoch: Current epoch number

        Returns:
            bool: Whether to stop training
        """
        if self.mode == 'max':
            score = val_metric
            if self.best_score is None:
                self.best_score = score
                self.save_checkpoint(val_metric, model, epoch)
            elif score < self.best_score + self.delta:
                self.counter += 1
                if self.verbose:
                    print(f'    EarlyStopping counter: {self.counter} out of {self.patience}', flush=True)
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.save_checkpoint(val_metric, model, epoch)
                self.counter = 0

        elif self.mode == 'min':
            score = val_metric
            if self.best_score is None:
                self.best_score = score
                self.save_checkpoint(val_metric, model, epoch)
            elif score > self.best_score - self.delta:
                self.counter += 1
                if self.verbose:
                    print(f'    EarlyStopping counter: {self.counter} out of {self.patience}', flush=True)
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.save_checkpoint(val_metric, model, epoch)
                self.counter = 0

        return self.early_stop

    def save_checkpoint(self, val_metric, model, epoch):
        """Saves model when validation metric improves."""
        if self.verbose:
            print(f'  ★ Validation metric improved ({self.val_score:.6f} --> {val_metric:.6f}). '
                  f'Saving model to {self.save_path} ...', flush=True)
        torch.save(model.state_dict(), self.save_path)
        self.val_score = val_metric
        self.best_epoch = epoch


# =============================================================================
# GNN Model Definitions
# =============================================================================

class GATModel(nn.Module):
    """Graph Attention Network for Node Classification with Edge Features"""

    def __init__(self, num_features, n_classes, n_hidden, num_gnn_layers, n_heads,
                 dropout, final_dropout, edge_dim=None, **kwargs):
        super(GATModel, self).__init__()

        self.convs = nn.ModuleList()
        # First layer: can use edge features if provided
        # MEMORY OPTIMIZATION: Use concat=False to reduce memory during attention
        self.convs.append(GATConv(num_features, n_hidden, heads=n_heads, dropout=dropout, 
                                   edge_dim=edge_dim, concat=False))

        for _ in range(num_gnn_layers - 2):
            self.convs.append(GATConv(n_hidden, n_hidden, heads=n_heads, dropout=dropout, 
                                      edge_dim=edge_dim, concat=False))

        self.convs.append(GATConv(n_hidden, n_hidden, heads=1, dropout=dropout, 
                                  edge_dim=edge_dim, concat=False))

        self.fc1 = nn.Linear(n_hidden, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_classes)
        self.final_dropout = nn.Dropout(final_dropout)

    def forward(self, x, edge_index, edge_attr=None, **kwargs):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
        x = self.convs[-1](x, edge_index, edge_attr=edge_attr)

        x = F.elu(self.fc1(x))
        x = self.final_dropout(x)
        x = self.fc2(x)
        return x


class GINEModel(nn.Module):
    """Graph Isomorphism Network for Node Classification"""

    def __init__(self, num_features, n_classes, n_hidden, num_gnn_layers,
                 dropout, final_dropout, **kwargs):
        super(GINEModel, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(GINConv(
            nn.Sequential(
                nn.Linear(num_features, n_hidden),
                nn.ReLU(),
                nn.Linear(n_hidden, n_hidden)
            )
        ))

        for _ in range(num_gnn_layers - 1):
            self.convs.append(GINConv(
                nn.Sequential(
                    nn.Linear(n_hidden, n_hidden),
                    nn.ReLU(),
                    nn.Linear(n_hidden, n_hidden)
                )
            ))

        self.fc1 = nn.Linear(n_hidden, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_classes)
        self.final_dropout = nn.Dropout(final_dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, **kwargs):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)

        x = F.relu(self.fc1(x))
        x = self.final_dropout(x)
        x = self.fc2(x)
        return x


class PNAModel(nn.Module):
    """Principal Neighbourhood Aggregation Network for Node Classification"""

    def __init__(self, num_features, n_classes, n_hidden, num_gnn_layers,
                 dropout, final_dropout, deg, aggregators, scalers, **kwargs):
        super(PNAModel, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(PNAConv(
            num_features, n_hidden,
            aggregators=aggregators,
            scalers=scalers,
            deg=deg,
            post_layers=1
        ))

        for _ in range(num_gnn_layers - 1):
            self.convs.append(PNAConv(
                n_hidden, n_hidden,
                aggregators=aggregators,
                scalers=scalers,
                deg=deg,
                post_layers=1
            ))

        self.fc1 = nn.Linear(n_hidden, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_classes)
        self.final_dropout = nn.Dropout(final_dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, **kwargs):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)

        x = F.relu(self.fc1(x))
        x = self.final_dropout(x)
        x = self.fc2(x)
        return x


class RGCNModel(nn.Module):
    """Relational Graph Convolutional Network for Node Classification"""

    def __init__(self, num_features, n_classes, n_hidden, num_gnn_layers,
                 num_relations, n_bases, dropout, final_dropout, **kwargs):
        super(RGCNModel, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(RGCNConv(num_features, n_hidden, num_relations, num_bases=n_bases))

        for _ in range(num_gnn_layers - 1):
            self.convs.append(RGCNConv(n_hidden, n_hidden, num_relations, num_bases=n_bases))

        self.fc1 = nn.Linear(n_hidden, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_classes)
        self.final_dropout = nn.Dropout(final_dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, **kwargs):
        for conv in self.convs:
            x = conv(x, edge_index, edge_type)
            x = F.relu(x)
            x = self.dropout(x)

        x = F.relu(self.fc1(x))
        x = self.final_dropout(x)
        x = self.fc2(x)
        return x


def create_model(model_type, classification_type, **kwargs):
    """Factory function to create GNN models"""
    if classification_type == 'node':
        if model_type == 'GAT':
            return GATModel(**kwargs)
        elif model_type == 'GINE':
            return GINEModel(**kwargs)
        elif model_type == 'PNA':
            return PNAModel(**kwargs)
        elif model_type == 'RGCN':
            return RGCNModel(**kwargs)

    raise ValueError(f"Unknown model_type or classification_type: {model_type}, {classification_type}")


# =============================================================================
# Data Loading Function
# =============================================================================

def load_graph_data(edge_list_path, feat_path, test_size=0.15, val_size=0.15, random_state=42):
    """
    Load and combine edge list with edge features and node features into a single Data object.

    Data Sources:
        - edge_list_path: Edge list CSV with sender_id, receiver_id, edge_type, edge_label, and edge features
        - feat_path: Node feature file containing node_id, Is_Laundering labels, and latent dimensions

    Args:
        edge_list_path: Path to edge_list.csv file
        feat_path: Path to node features CSV file
        test_size: Fraction of nodes for test set
        val_size: Fraction of nodes for validation set
        random_state: Random seed for splitting

    Returns:
        PyTorch Geometric Data object with full graph and edge attributes
    """
    print(f"\n{'='*80}")
    print("LOADING GRAPH DATA")
    print(f"{'='*80}")
    print_memory_usage("Start of data loading")

    # -------------------------------------------------------------------------
    # Step 1: Load Node Features and Labels
    # -------------------------------------------------------------------------
    print(f"\n[1/6] Loading node features from: {feat_path}", flush=True)

    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Node feature file not found: {feat_path}")

    # MEMORY OPTIMIZATION: Specify dtype for efficient memory usage
    # Read with low_memory=False for better dtype inference
    print(f"  Loading with optimized dtypes...", flush=True)
    node_df = pd.read_csv(feat_path, low_memory=False)
    
    print(f"  ✓ Loaded {len(node_df)} nodes", flush=True)
    print_memory_usage("After loading node features")

    # Validate required columns
    if 'node_id' not in node_df.columns:
        raise ValueError(f"'node_id' column not found in {feat_path}. Columns: {node_df.columns.tolist()}")
    if 'Is_Laundering' not in node_df.columns:
        raise ValueError(f"'Is_Laundering' column not found in {feat_path}")

    # MEMORY OPTIMIZATION: Convert to most efficient dtypes
    # Note: node_id may be alphanumeric (e.g., '1004286A8'), so keep as string/object
    # Only convert numeric columns to efficient dtypes
    node_df['Is_Laundering'] = node_df['Is_Laundering'].astype(np.int8)
    
    # Convert all latent feature columns to float32
    feature_cols = [col for col in node_df.columns if col.startswith('latent_')]
    if len(feature_cols) == 0:
        raise ValueError(f"No 'latent_*' columns found in {feat_path}")
    
    for col in feature_cols:
        node_df[col] = node_df[col].astype(np.float32)
    
    print(f"  ✓ Converted columns to memory-efficient dtypes (keeping node_id as-is, int8, float32)", flush=True)
    print_memory_usage("After dtype conversion")

    # Create node ID to index mapping (zero-based)
    node_df = node_df.sort_values(by='node_id').reset_index(drop=True)
    node_ids = node_df['node_id'].values
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    idx_to_node = {idx: node_id for node_id, idx in node_to_idx.items()}
    print(f"  ✓ Created node mapping: {len(node_to_idx)} unique nodes", flush=True)

    # MEMORY OPTIMIZATION: Extract features as float32 explicitly
    x = torch.from_numpy(node_df[feature_cols].values.astype(np.float32))
    num_features = x.shape[1]
    print(f"  ✓ Node features shape: {x.shape} ({num_features} latent dimensions)", flush=True)
    print_memory_usage("After creating feature tensor")

    # MEMORY OPTIMIZATION: Extract labels as int64 (LongTensor)
    y = torch.from_numpy(node_df['Is_Laundering'].values.astype(np.int64))
    num_laundering = (y == 1).sum().item()
    num_legitimate = (y == 0).sum().item()
    print(f"  ✓ Labels: {num_laundering} laundering ({100*num_laundering/len(y):.2f}%), "
          f"{num_legitimate} legitimate ({100*num_legitimate/len(y):.2f}%)", flush=True)

    if num_laundering == 0 or num_legitimate == 0:
        raise ValueError("Dataset has only one class! Cannot train binary classifier.")
    
    # MEMORY OPTIMIZATION: Delete node DataFrame immediately after extraction
    print(f"\n  🗑️  Deleting node DataFrame to free memory...", flush=True)
    del node_df
    gc.collect()
    print_memory_usage("After deleting node DataFrame")

    # -------------------------------------------------------------------------
    # Step 2: Load Edge List with Edge Features
    # -------------------------------------------------------------------------
    print(f"\n[2/6] Loading edge list with features from: {edge_list_path}", flush=True)

    if not os.path.exists(edge_list_path):
        raise FileNotFoundError(f"Edge list file not found: {edge_list_path}")

    # MEMORY OPTIMIZATION: Load with low_memory=False and dtype specification
    # First, peek at the file to determine columns
    print(f"  Loading with optimized dtypes...", flush=True)
    edge_df = pd.read_csv(edge_list_path, low_memory=False)
    print(f"  ✓ Loaded {len(edge_df)} edges with {len(edge_df.columns)} columns", flush=True)
    print(f"  ✓ Edge columns: {edge_df.columns.tolist()}", flush=True)
    print_memory_usage("After loading edge list data")
    
    # MEMORY OPTIMIZATION: Convert structural columns to efficient dtypes
    # Note: sender_id and receiver_id may be alphanumeric strings, keep as-is
    if 'edge_type' in edge_df.columns:
        edge_df['edge_type'] = edge_df['edge_type'].astype(np.int8)
    if 'edge_label' in edge_df.columns:
        edge_df['edge_label'] = edge_df['edge_label'].astype(np.int8)
    
    # Convert all numerical edge feature columns to float32
    exclude_cols = {'sender_id', 'receiver_id', 'edge_type', 'edge_label', 'timestamp', 'payment_format'}
    for col in edge_df.columns:
        if col not in exclude_cols and edge_df[col].dtype in [np.float64, 'float64']:
            edge_df[col] = edge_df[col].astype(np.float32)
    
    print(f"  ✓ Converted columns to memory-efficient dtypes", flush=True)
    print_memory_usage("After dtype conversion for edges")

    # Validate required columns in edge list
    required_edge_cols = ['sender_id', 'receiver_id', 'edge_type']
    missing_cols = [col for col in required_edge_cols if col not in edge_df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns in edge list: {missing_cols}. "
                        f"Available: {edge_df.columns.tolist()}")
    
    sender_col = 'sender_id'
    receiver_col = 'receiver_id'
    relation_col = 'edge_type'
    
    print(f"  ✓ Using columns: sender='{sender_col}', receiver='{receiver_col}', relation='{relation_col}'", flush=True)

    # DEBUG: Check node ID formats
    print(f"    Sample edge sender IDs: {edge_df[sender_col].head(5).tolist()}", flush=True)
    print(f"    Sample feature node IDs: {list(node_to_idx.keys())[:5]}", flush=True)
    print(f"    Sender col dtype: {edge_df[sender_col].dtype}, Feature node_id dtype: {type(list(node_to_idx.keys())[0])}", flush=True)

    # Filter edges to only include nodes that exist in node features
    initial_edges = len(edge_df)
    edge_df = edge_df[
        edge_df[sender_col].isin(node_to_idx) &
        edge_df[receiver_col].isin(node_to_idx)
    ]
    print(f"  ✓ Filtered to {len(edge_df)} edges (removed {initial_edges - len(edge_df)} "
          f"edges with unmapped nodes)", flush=True)

    if len(edge_df) == 0:
        raise ValueError(f"No valid edges after filtering! Check that node IDs in {edge_list_path} "
                        f"match node IDs in {feat_path}")

    # -------------------------------------------------------------------------
    # Step 3: Create Edge Index and Extract Edge Features
    # -------------------------------------------------------------------------
    print(f"\n[3/6] Creating edge index and extracting edge features...", flush=True)
    
    # MEMORY OPTIMIZATION: Use int64 for edge indices (PyG requirement)
    senders = edge_df[sender_col].map(node_to_idx).values.astype(np.int64)
    receivers = edge_df[receiver_col].map(node_to_idx).values.astype(np.int64)
    edge_index = torch.from_numpy(np.array([senders, receivers], dtype=np.int64))
    print(f"  ✓ Edge index shape: {edge_index.shape}", flush=True)
    print_memory_usage("After creating edge index tensor")

    # Check for self-loops
    self_loops = (edge_index[0] == edge_index[1]).sum().item()
    if self_loops > 0:
        print(f"    Found {self_loops} self-loops (keeping them)", flush=True)
    
    # MEMORY OPTIMIZATION: Extract edge features (exclude graph structure columns)
    exclude_cols = {'sender_id', 'receiver_id', 'edge_type', 'edge_label', 'timestamp', 'payment_format'}
    edge_feature_cols = [col for col in edge_df.columns if col not in exclude_cols]
    
    if len(edge_feature_cols) > 0:
        # MEMORY OPTIMIZATION: Create edge attribute tensor as float32 explicitly
        edge_attr_data = edge_df[edge_feature_cols].values.astype(np.float32)
        # Replace any NaN/inf with 0
        edge_attr_data = np.nan_to_num(edge_attr_data, nan=0.0, posinf=0.0, neginf=0.0)
        edge_attr = torch.from_numpy(edge_attr_data)
        print(f"  ✓ Edge attributes shape: {edge_attr.shape} ({len(edge_feature_cols)} features)", flush=True)
        print(f"  ✓ Edge feature columns: {edge_feature_cols[:10]}{'...' if len(edge_feature_cols) > 10 else ''}", flush=True)
        print_memory_usage("After creating edge attributes tensor")
    else:
        edge_attr = None
        print(f"  ⚠ No edge features found (only graph structure)", flush=True)

    # -------------------------------------------------------------------------
    # Step 4: Process Edge Types (for RGCN)
    # -------------------------------------------------------------------------
    print(f"\n[4/6] Processing edge types...", flush=True)
    
    # MEMORY OPTIMIZATION: Edge types as int64 from int8 source
    edge_type = torch.from_numpy(edge_df[relation_col].values.astype(np.int64))
    num_relations = int(edge_type.max().item()) + 1
    
    print(f"  ✓ Edge types: {num_relations} unique relation types", flush=True)
    print(f"  ✓ Edge type distribution: {edge_type.unique().tolist()}", flush=True)
    print_memory_usage("After processing edge type tensor")

    # MEMORY OPTIMIZATION: Delete edge DataFrame and temporary arrays - no longer needed
    print(f"\n  🗑️  Deleting edge DataFrame to free memory...", flush=True)
    del edge_df
    del senders
    del receivers
    gc.collect()
    print_memory_usage("After deleting edge DataFrame and temporary arrays")

    # -------------------------------------------------------------------------
    # Step 5: Compute Node Degrees (for PNA)
    # -------------------------------------------------------------------------
    print(f"\n[5/6] Computing node degrees for PNA...", flush=True)
    num_nodes = len(node_to_idx)

    # Compute in-degree for each node
    in_degree = degree(edge_index[1], num_nodes=num_nodes, dtype=torch.long)

    # CRITICAL FIX: PNA expects a HISTOGRAM of degrees, not per-node degrees
    # Create histogram: deg[d] = number of nodes with degree d
    max_degree = in_degree.max().item()
    deg = torch.bincount(in_degree, minlength=max_degree + 1).float()

    # Clamp to prevent division by zero in PNA scalers
    deg = torch.clamp(deg, min=1.0)

    print(f"  ✓ Degree histogram shape: {deg.shape} (max degree: {max_degree})", flush=True)
    print(f"  ✓ Degree statistics: min={in_degree.min().item()}, "
          f"max={in_degree.max().item()}, mean={in_degree.float().mean().item():.2f}", flush=True)
    
    # MEMORY OPTIMIZATION: Delete in_degree tensor after histogram creation
    del in_degree
    gc.collect()
    print_memory_usage("After computing degree histogram")

    # -------------------------------------------------------------------------
    # Step 6: Create Train/Val/Test Splits
    # -------------------------------------------------------------------------
    print(f"\n[6/6] Creating stratified train/val/test splits...", flush=True)
    indices = np.arange(num_nodes, dtype=np.int32)

    # First split: train+val vs test
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=y.numpy(),
        random_state=random_state
    )

    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size_adjusted,
        stratify=y[train_val_idx].numpy(),
        random_state=random_state
    )

    # MEMORY OPTIMIZATION: Create boolean masks efficiently
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    
    # MEMORY OPTIMIZATION: Delete temporary index arrays
    del indices, train_val_idx, train_idx, val_idx, test_idx
    gc.collect()

    # Print split statistics
    print(f"  ✓ Split sizes:", flush=True)
    print(f"    Train: {train_mask.sum().item()} nodes ({100*train_mask.sum().item()/num_nodes:.1f}%) - "
          f"Laundering: {y[train_mask].sum().item()}/{train_mask.sum().item()} "
          f"({100*y[train_mask].sum().item()/train_mask.sum().item():.1f}%)", flush=True)
    print(f"    Val:   {val_mask.sum().item()} nodes ({100*val_mask.sum().item()/num_nodes:.1f}%) - "
          f"Laundering: {y[val_mask].sum().item()}/{val_mask.sum().item()} "
          f"({100*y[val_mask].sum().item()/val_mask.sum().item():.1f}%)", flush=True)
    print(f"    Test:  {test_mask.sum().item()} nodes ({100*test_mask.sum().item()/num_nodes:.1f}%) - "
          f"Laundering: {y[test_mask].sum().item()}/{test_mask.sum().item()} "
          f"({100*y[test_mask].sum().item()/test_mask.sum().item():.1f}%)", flush=True)

    # Validate splits have positive examples
    if y[train_mask].sum() == 0 or y[val_mask].sum() == 0 or y[test_mask].sum() == 0:
        raise ValueError("Split resulted in zero positive examples in one or more sets!")

    print_memory_usage("After creating train/val/test splits")

    # -------------------------------------------------------------------------
    # Create PyG Data Object
    # -------------------------------------------------------------------------
    # MEMORY OPTIMIZATION: All tensors are now float32/int32/int64/bool as appropriate
    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_attr=edge_attr,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_nodes,
        num_features=num_features,
        num_relations=num_relations,
        deg=deg
    )

    # MEMORY OPTIMIZATION: Delete temporary variables no longer needed
    del node_to_idx, idx_to_node
    gc.collect()

    print(f"\n{'='*80}", flush=True)
    print("GRAPH CONSTRUCTION COMPLETE", flush=True)
    print(f"{'='*80}", flush=True)
    print(data, flush=True)
    print(f"  x dtype: {data.x.dtype}, edge_index dtype: {data.edge_index.dtype}", flush=True)
    if data.edge_attr is not None:
        print(f"  edge_attr dtype: {data.edge_attr.dtype}", flush=True)
    print_memory_usage("After creating PyG Data object")
    print(f"{'='*80}\n", flush=True)

    return data


# =============================================================================
# Loss Function Setup
# =============================================================================

def get_loss_function(data, args, device):
    """
    Create Focal Loss with balanced class weights or manual alpha.

    Args:
        data: PyG Data object
        args: Command line arguments
        device: torch device

    Returns:
        FocalLoss instance
    """
    print(f"\n{'='*80}", flush=True)
    print("INITIALIZING FOCAL LOSS", flush=True)
    print(f"{'='*80}", flush=True)

    # Compute class weights on training data only
    y_train = data.y[data.train_mask].cpu().numpy()

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training set has only one class!")

    # Determine alpha: manual (for Optuna) or automatic (class weights)
    if args.alpha is not None:
        # Manual alpha specified (Optuna tuning mode)
        alpha = args.alpha
        print(f"  Using manual alpha: {alpha}", flush=True)
        print(f"  Class weights: [1-alpha={1-alpha:.4f}, alpha={alpha:.4f}]", flush=True)
    else:
        # Automatic class balancing (default mode)
        classes = np.array([0, 1])
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        alpha = torch.FloatTensor(class_weights).to(device)
        print(f"  Using automatic class weights (alpha_t): {class_weights}", flush=True)

    print(f"  Gamma (focusing parameter): {args.gamma}", flush=True)
    print(f"  Mode: {'Optuna tuning' if args.alpha is not None else 'Automatic balancing'}", flush=True)
    print(f"{'='*80}\n", flush=True)

    return FocalLoss(alpha=alpha, gamma=args.gamma)


# =============================================================================
# Training and Evaluation Functions
# =============================================================================

def train_epoch(model, data, optimizer, criterion, model_type, gradient_clip=1.0):
    """
    Train model for one epoch on the full graph.

    Args:
        model: GNN model
        data: PyG Data object
        optimizer: Optimizer
        criterion: Loss function
        model_type: Model architecture name
        gradient_clip: Max gradient norm

    Returns:
        Training loss
    """
    model.train()
    optimizer.zero_grad()

    # MEMORY OPTIMIZATION: Use torch.no_grad() context for inference on non-training nodes
    # and enable gradient checkpointing if available
    try:
        # Forward pass on full graph (model-specific)
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        
        if model_type == 'RGCN':
            logits = model(data.x, data.edge_index, edge_type=data.edge_type)
        else:
            logits = model(data.x, data.edge_index, edge_attr=edge_attr)

        # Compute loss only on training nodes
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])

        # Backward pass with gradient clipping
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()

        return loss.item()
        
    except RuntimeError as e:
        if "allocate memory" in str(e) or "out of memory" in str(e):
            print(f"\n  ERROR: Out of memory during forward pass!", flush=True)
            print(f"  Memory error: {str(e)[:200]}", flush=True)
            print(f"\n  SUGGESTIONS:", flush=True)
            print(f"    1. Reduce --hidden_dim (current: {model.fc1.in_features if hasattr(model, 'fc1') else 'N/A'})", flush=True)
            print(f"    2. Reduce --num_layers (current: {len(model.convs) if hasattr(model, 'convs') else 'N/A'})", flush=True)
            if model_type == 'GAT':
                print(f"    3. Reduce --n_heads (current: GAT model)", flush=True)
            print(f"    4. Use a simpler model (GINE instead of GAT)", flush=True)
            print(f"    5. Request more memory in SLURM (current limit causing issues)", flush=True)
            raise
        else:
            raise


@torch.no_grad()
def evaluate(model, data, mask, criterion, model_type):
    """
    Evaluate model on specified node set (full-graph inference).

    Args:
        model: GNN model
        data: PyG Data object
        mask: Boolean mask for nodes to evaluate
        criterion: Loss function
        model_type: Model architecture name

    Returns:
        Dictionary of metrics
    """
    model.eval()

    # Validate mask is not empty
    if mask.sum() == 0:
        raise ValueError("Evaluation mask is empty!")

    # Forward pass on full graph (model-specific)
    edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
    
    if model_type == 'RGCN':
        logits = model(data.x, data.edge_index, edge_type=data.edge_type)
    else:
        logits = model(data.x, data.edge_index, edge_attr=edge_attr)

    # Get subset for evaluation
    logits_subset = logits[mask]
    y_subset = data.y[mask]

    # Compute loss
    loss = criterion(logits_subset, y_subset).item()

    # Get predictions and probabilities
    preds = logits_subset.argmax(dim=1).cpu().numpy()
    y_true = y_subset.cpu().numpy()
    probs = F.softmax(logits_subset, dim=1)[:, 1].cpu().numpy()

    # Check for NaN values
    if np.isnan(probs).any():
        print("    WARNING: NaN values detected in predictions!", flush=True)
        probs = np.nan_to_num(probs, nan=0.0)

    # Compute metrics
    metrics = {
        'loss': loss,
        'auroc': roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else 0.0,
        'auprc': average_precision_score(y_true, probs) if len(np.unique(y_true)) > 1 else 0.0,
        'f1': f1_score(y_true, preds, zero_division=0),
        'precision': precision_score(y_true, preds, zero_division=0),
        'recall': recall_score(y_true, preds, zero_division=0),
        'predictions': preds,
        'probabilities': probs,
        'targets': y_true
    }

    return metrics


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    """Main training orchestration function."""

    # -------------------------------------------------------------------------
    # Argument Parsing
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description='Full-Graph GNN Training for Anti-Money Laundering Detection'
    )

    # Model arguments
    parser.add_argument('--model_type', type=str, default='GAT',
                        choices=['GAT', 'GINE', 'PNA', 'RGCN'],
                        help='GNN architecture to use')

    # Data arguments
    parser.add_argument('--autoencoder_type', type=str, default='ae',
                        choices=['ae', 'vae'],
                        help='AutoEncoder type (ae or vae)')
    parser.add_argument('--latent_dim', type=int, default=32,
                        choices=[16, 32, 48, 64],
                        help='Latent dimension size')
    parser.add_argument('--dataset_size', type=str, default='Small',
                        choices=['Small', 'Large'],
                        help='Dataset size (Small or Large)')

    # Training arguments
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension size')
    parser.add_argument('--num_layers', type=int, default=3,
                        help='Number of GNN layers')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Max number of training epochs')
    parser.add_argument('--patience', type=int, default=30,
                        help='Early stopping patience')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout rate for GNN layers')
    parser.add_argument('--final_dropout', type=float, default=0.5,
                        help='Dropout rate for final classifier')

    # Model-specific arguments
    parser.add_argument('--n_heads', type=int, default=4,
                        help='Number of attention heads (GAT)')
    parser.add_argument('--n_bases', type=int, default=4,
                        help='Number of bases for RGCN')
    parser.add_argument('--rgcn_num_relations', type=int, default=8,
                        help='Number of relations for RGCN')

    # Loss function arguments (Optuna-tunable)
    parser.add_argument('--gamma', type=float, default=2.0,
                        help='Focal loss gamma (focusing parameter, 0=CE). Range: [0, 5]')
    parser.add_argument('--alpha', type=float, default=None,
                        help='Focal loss alpha (weight for positive class). Range: [0.1, 0.9]. '
                             'If None, uses automatic class balancing.')

    # Other arguments
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--model_save_dir', type=str,
                        default='./Models/IBM/Small/node/newTrain/',
                        help='Directory to save best model checkpoints')
    parser.add_argument('--gradient_clip', type=float, default=1.0,
                        help='Max gradient norm for clipping')

    args = parser.parse_args()

    # Construct feature file name from autoencoder_type and latent_dim
    feature_file = f"{args.autoencoder_type}_{args.latent_dim}d.csv"

    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}", flush=True)
    print("FULL-GRAPH GNN TRAINING FOR ANTI-MONEY LAUNDERING DETECTION", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"{'='*80}\n", flush=True)

    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Set device
    print(f"\n[GPU DIAGNOSTICS]", flush=True)
    print(f"  PyTorch version: {torch.__version__}", flush=True)
    print(f"  CUDA available: {torch.cuda.is_available()}", flush=True)
    print(f"  CUDA version (PyTorch): {torch.version.cuda if torch.cuda.is_available() else 'N/A'}", flush=True)
    print(f"  Number of GPUs: {torch.cuda.device_count()}", flush=True)

    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'
    print(f"\nDevice: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)
    else:
        print(f"  WARNING: CUDA not available! Training will be VERY slow on CPU.", flush=True)
        print(f"  This might be because:", flush=True)
        print(f"    1. PyTorch installed without CUDA support (CPU-only)", flush=True)
        print(f"    2. CUDA drivers not properly installed", flush=True)
        print(f"    3. GPU not visible to the job (check SLURM GPU allocation)", flush=True)

    # -------------------------------------------------------------------------
    # Load Data
    # -------------------------------------------------------------------------
    base_path = os.path.dirname(os.path.abspath(__file__))

    # Use edge_list.csv which contains graph structure and edge features
    edge_list_path = os.path.join(base_path, 'Datasets', 'Processed', 'IBM',
                                   args.dataset_size, 'Node', 'edge_list.csv')

    feat_path = os.path.join(base_path, 'Datasets', 'Processed', 'IBM',
                             args.dataset_size, 'Node', feature_file)

    try:
        data = load_graph_data(edge_list_path, feat_path)
        data = data.to(device)
        print_memory_usage("After moving data to device")
    except Exception as e:
        print(f"\n ERROR loading data: {e}", flush=True)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Build Model
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}", flush=True)
    print("BUILDING MODEL", flush=True)
    print(f"{'='*80}", flush=True)

    model_kwargs = {
        'num_features': data.num_features,
        'n_classes': 2,
        'n_hidden': args.hidden_dim,
        'num_gnn_layers': args.num_layers,
        'dropout': args.dropout,
        'final_dropout': args.final_dropout,
    }

    if args.model_type == 'GAT':
        model_kwargs['n_heads'] = args.n_heads
        # Add edge dimension if edge features are present
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            model_kwargs['edge_dim'] = data.edge_attr.shape[1]
            print(f"  Model: GAT with {args.n_heads} attention heads and {model_kwargs['edge_dim']} edge features", flush=True)
        else:
            print(f"  Model: GAT with {args.n_heads} attention heads (no edge features)", flush=True)

    elif args.model_type == 'GINE':
        print(f"  Model: GINE (Graph Isomorphism Network)", flush=True)

    elif args.model_type == 'PNA':
        model_kwargs['aggregators'] = ['mean', 'min', 'max', 'std']
        model_kwargs['scalers'] = ['identity', 'amplification', 'attenuation']
        model_kwargs['deg'] = data.deg
        print(f"  Model: PNA (Principal Neighbourhood Aggregation)", flush=True)
        print(f"  ✓ Using degree histogram with {len(data.deg)} bins", flush=True)

    elif args.model_type == 'RGCN':
        model_kwargs['num_relations'] = data.num_relations
        model_kwargs['n_bases'] = min(args.n_bases, data.num_relations)
        print(f"  Model: RGCN with {data.num_relations} relations, {model_kwargs['n_bases']} bases", flush=True)
        # Note: rgcn_num_relations parameter is for config string only, actual relations come from data

    try:
        model = create_model(args.model_type, 'node', **model_kwargs)
        model = model.to(device)
        print_memory_usage("After creating and moving model to device")
    except Exception as e:
        print(f"\n ERROR building model: {e}", flush=True)
        sys.exit(1)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {num_params:,}", flush=True)
    print(f"{'='*80}\n", flush=True)

    # -------------------------------------------------------------------------
    # Setup Training
    # -------------------------------------------------------------------------
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    try:
        criterion = get_loss_function(data, args, device)
    except Exception as e:
        print(f"\n ERROR setting up loss function: {e}", flush=True)
        sys.exit(1)

    # Setup for model checkpointing
    os.makedirs(args.model_save_dir, exist_ok=True)

    # Generate descriptive filename matching run_updated_training.sh style
    lr_clean = str(args.learning_rate).replace('.', '_')

    # Build filename with all relevant parameters
    model_filename = (f"{args.model_type.lower()}_node_{args.autoencoder_type}_{args.latent_dim}d_"
                     f"e{args.epochs}_lr{lr_clean}_h{args.hidden_dim}")

    # Add model-specific parameters
    if args.model_type == 'GAT':
        model_filename += f"_heads{args.n_heads}"
    elif args.model_type == 'RGCN':
        model_filename += f"_rel{args.rgcn_num_relations}_bases{args.n_bases}"

    model_filename += ".pth"
    model_save_path = os.path.join(args.model_save_dir, model_filename)

    early_stopper = EarlyStopping(
        patience=args.patience,
        save_path=model_save_path,
        verbose=True
    )

    # -------------------------------------------------------------------------
    # Training Loop
    # -------------------------------------------------------------------------
    print(f"{'='*80}", flush=True)
    print("STARTING TRAINING", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Max epochs: {args.epochs}", flush=True)
    print(f"  Early stopping patience: {args.patience}", flush=True)
    print(f"  Learning rate: {args.learning_rate}", flush=True)
    print(f"  Gradient clipping: {args.gradient_clip}", flush=True)
    print(f"{'='*80}\n", flush=True)

    print_memory_usage("Before training loop starts")

    training_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()

        try:
            train_loss = train_epoch(model, data, optimizer, criterion,
                                    args.model_type, args.gradient_clip)
            val_metrics = evaluate(model, data, data.val_mask, criterion, args.model_type)
        except Exception as e:
            print(f"\n ERROR during training/evaluation at epoch {epoch}: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)

        epoch_time = time.time() - epoch_start_time

        print(f"Epoch {epoch:03d}/{args.epochs} | Time: {epoch_time:.2f}s | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} | "
              f"Val AUPRC: {val_metrics['auprc']:.4f} | "
              f"Val F1: {val_metrics['f1']:.4f} | "
              f"Val Recall: {val_metrics['recall']:.4f}", flush=True)

        # Memory check after first epoch and every 10 epochs
        if epoch == 1 or epoch % 5 == 0:
            print_memory_usage(f"After epoch {epoch}")

        # Early stopping
        if early_stopper(val_metrics['auprc'], model, epoch):
            print(f"\n   Early stopping triggered after {epoch} epochs.", flush=True)
            break

    total_training_time = time.time() - training_start_time

    # -------------------------------------------------------------------------
    # Final Evaluation on Test Set
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}", flush=True)
    print("FINAL EVALUATION ON TEST SET", flush=True)
    print(f"{'='*80}", flush=True)

    # Load best model from checkpoint
    print(f"  Loading best model from: {model_save_path}", flush=True)
    try:
        model.load_state_dict(torch.load(model_save_path))
    except Exception as e:
        print(f"    WARNING: Could not load checkpoint: {e}", flush=True)
        print(f"  Using current model state instead.", flush=True)

    # Evaluate on test set
    try:
        test_metrics = evaluate(model, data, data.test_mask, criterion, args.model_type)
    except Exception as e:
        print(f"\n ERROR during test evaluation: {e}", flush=True)
        sys.exit(1)

    print(f"\nTest Set Performance:", flush=True)
    print(f"  Loss:      {test_metrics['loss']:.4f}", flush=True)
    print(f"  AUROC:     {test_metrics['auroc']:.4f}", flush=True)
    print(f"  AUPRC:     {test_metrics['auprc']:.4f}", flush=True)
    print(f"  F1 Score:  {test_metrics['f1']:.4f}", flush=True)
    print(f"  Precision: {test_metrics['precision']:.4f}", flush=True)
    print(f"  Recall:    {test_metrics['recall']:.4f}", flush=True)

    # Confusion matrix
    cm = confusion_matrix(test_metrics['targets'], test_metrics['predictions'])
    print(f"\nConfusion Matrix:", flush=True)
    print(f"  TN: {cm[0, 0]:>6d}  |  FP: {cm[0, 1]:>6d}", flush=True)
    print(f"  FN: {cm[1, 0]:>6d}  |  TP: {cm[1, 1]:>6d}", flush=True)

    print(f"\nClassification Report:", flush=True)
    print(classification_report(
        test_metrics['targets'],
        test_metrics['predictions'],
        target_names=['Legitimate', 'Laundering'],
        digits=4
    ), flush=True)

    # -------------------------------------------------------------------------
    # Training Summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}", flush=True)
    print("TRAINING SUMMARY", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"Model: {args.model_type}, AutoEncoder: {args.autoencoder_type}, Latent Dim: {args.latent_dim}", flush=True)
    print(f"Best validation AUPRC: {early_stopper.best_score:.4f} at epoch {early_stopper.best_epoch}", flush=True)
    print(f"Training time: {total_training_time:.2f}s ({total_training_time/60:.2f}m)", flush=True)
    print(f"Test AUPRC: {test_metrics['auprc']:.4f}, Test F1: {test_metrics['f1']:.4f}", flush=True)
    print(f"Model saved to: {model_save_path}", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"{'='*80}\n", flush=True)


if __name__ == '__main__':
    main()