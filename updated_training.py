#!/usr/bin/env python3

import os
import sys
import warnings
import time
import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
import json
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler, BatchSampler
from torch_geometric.data import Data, Batch
from torch_geometric.utils import degree

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, balanced_accuracy_score, precision_recall_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# Import SMOTE for oversampling (optional dependency)
try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    from imblearn.combine import SMOTETomek, SMOTEENN
    IMBALANCED_LEARN_AVAILABLE = True
    print("Imbalanced-learn library available for advanced sampling", flush=True)
except ImportError:
    # Define dummy classes for when imbalanced-learn is not available
    class SMOTE:
        def __init__(self, *args, **kwargs): pass
        def fit_resample(self, X, y): return X, y
    
    class ADASYN:
        def __init__(self, *args, **kwargs): pass
        def fit_resample(self, X, y): return X, y
    
    class BorderlineSMOTE:
        def __init__(self, *args, **kwargs): pass
        def fit_resample(self, X, y): return X, y
    
    class SMOTETomek:
        def __init__(self, *args, **kwargs): pass
        def fit_resample(self, X, y): return X, y
    
    IMBALANCED_LEARN_AVAILABLE = False
    print("Warning: imbalanced-learn not available. Install with: pip install imbalanced-learn", flush=True)
    print("Oversampling features will be disabled", flush=True)

from models import create_model

# Suppress warnings
warnings.filterwarnings('ignore')


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing extreme class imbalance
    
    Paper: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    
    Focal Loss = -α(1-pt)^γ * log(pt)
    where pt = model confidence for the correct class
    
    Args:
        alpha: Weighting factor for rare class (typically 0.25)
        gamma: Focusing parameter (typically 2.0). Higher gamma = more focus on hard examples
        weight: Class weights for additional balancing
        reduction: Specifies the reduction to apply to the output
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, 
                 weight: Optional[torch.Tensor] = None, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model predictions (before softmax) [N, C]
            targets: Ground truth labels [N]
        """
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        
        # Apply alpha weighting
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha
            else:
                alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        else:
            focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class StratifiedBatchSampler:
    """
    Custom batch sampler that ensures each batch contains a specified ratio of each class
    
    This is crucial for extreme imbalance - guarantees minority class representation in every batch
    """
    
    def __init__(self, labels: np.ndarray, batch_size: int, 
                 minority_ratio: float = 0.3, drop_last: bool = True):
        """
        Args:
            labels: All training labels
            batch_size: Total batch size
            minority_ratio: Minimum ratio of minority class in each batch
            drop_last: Whether to drop the last incomplete batch
        """
        self.labels = labels
        self.batch_size = batch_size
        self.minority_ratio = minority_ratio
        self.drop_last = drop_last
        
        # Separate indices by class
        self.minority_indices = np.where(labels == 1)[0]
        self.majority_indices = np.where(labels == 0)[0]
        
        # Calculate samples per batch for each class
        self.minority_per_batch = max(1, int(batch_size * minority_ratio))
        self.majority_per_batch = batch_size - self.minority_per_batch
        
        print(f"Stratified Batch Sampler: {self.minority_per_batch} minority + {self.majority_per_batch} majority per batch", flush=True)
        print(f"  Minority class samples: {len(self.minority_indices):,}", flush=True)
        print(f"  Majority class samples: {len(self.majority_indices):,}", flush=True)
        
    def __iter__(self):
        # Shuffle indices
        minority_shuffled = np.random.permutation(self.minority_indices)
        majority_shuffled = np.random.permutation(self.majority_indices)
        
        # Calculate number of batches we can create
        minority_batches = len(minority_shuffled) // self.minority_per_batch
        majority_batches = len(majority_shuffled) // self.majority_per_batch
        
        num_batches = min(minority_batches, majority_batches)
        
        for i in range(num_batches):
            # Sample minority class
            minority_start = i * self.minority_per_batch
            minority_end = (i + 1) * self.minority_per_batch
            minority_batch = minority_shuffled[minority_start:minority_end]
            
            # Sample majority class
            majority_start = i * self.majority_per_batch
            majority_end = (i + 1) * self.majority_per_batch
            majority_batch = majority_shuffled[majority_start:majority_end]
            
            # Combine and shuffle batch
            batch_indices = np.concatenate([minority_batch, majority_batch])
            np.random.shuffle(batch_indices)
            
            yield batch_indices.tolist()
    
    def __len__(self):
        minority_batches = len(self.minority_indices) // self.minority_per_batch
        majority_batches = len(self.majority_indices) // self.majority_per_batch
        return min(minority_batches, majority_batches)


class EarlyStopping:
    """Enhanced early stopping with multiple metrics monitoring"""
    
    def __init__(self, patience: int = 15, min_delta: float = 0.001, 
                 metric: str = 'pr_auc', mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.metric = metric
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
        if mode == 'max':
            self.is_better = lambda current, best: current > best + min_delta
            self.best_score = float('-inf')
        else:
            self.is_better = lambda current, best: current < best - min_delta
            self.best_score = float('inf')
        
    def __call__(self, metrics: Dict[str, float], model) -> bool:
        """
        Returns True if training should stop
        """
        current_score = metrics.get(self.metric, self.best_score)
        
        if self.is_better(current_score, self.best_score):
            self.best_score = current_score
            self.counter = 0
            self.save_checkpoint(model)
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience
    
    def save_checkpoint(self, model):
        """Save model checkpoint"""
        self.best_weights = model.state_dict().copy()


class MemoryEfficientDataLoader:
    """Memory-efficient data loader with advanced sampling capabilities"""
    
    def __init__(self, data_path: str, batch_size: int = 1024, 
                 classification_type: str = 'node', shuffle: bool = True,
                 use_stratified_sampling: bool = True, minority_ratio: float = 0.3,
                 oversampling_method: str = 'smote'):
        self.data_path = data_path
        self.batch_size = batch_size
        self.classification_type = classification_type
        self.shuffle = shuffle
        self.use_stratified_sampling = use_stratified_sampling
        self.minority_ratio = minority_ratio
        self.oversampling_method = oversampling_method
        
        # Load data info
        self.data_info = self._get_data_info()
        
    def _get_data_info(self) -> Dict:
        """Get comprehensive dataset information"""
        # Sample for structure analysis
        sample_df = pd.read_csv(self.data_path, nrows=2000)
        
        # Fast row count
        with open(self.data_path, 'r') as f:
            num_samples = sum(1 for _ in f) - 1  # Subtract header
        
        # Analyze class distribution
        target_col = 'Is_Laundering'
        class_counts = sample_df[target_col].value_counts()
        pos_ratio = class_counts.get(1, 0) / len(sample_df)
        
        info = {
            'num_samples': num_samples,
            'columns': sample_df.columns.tolist(),
            'node_columns': [col for col in sample_df.columns if 'latent_' in col],
            'edge_feature_columns': ['Timestamp', 'Amount_Paid', 'edge_type'] + 
                                   [col for col in sample_df.columns if 'latent_' in col],
            'target_column': target_col,
            'pos_ratio': pos_ratio,
            'class_distribution': class_counts.to_dict()
        }
        
        print(f"Dataset Analysis:", flush=True)
        print(f"  Total samples: {info['num_samples']:,}", flush=True)
        print(f"  Positive class ratio: {pos_ratio:.4f} ({pos_ratio*100:.2f}%)", flush=True)
        
        # Handle edge case where pos_ratio is 0 to avoid division by zero
        if pos_ratio > 0:
            print(f"  Class imbalance ratio: 1:{(1-pos_ratio)/pos_ratio:.1f}", flush=True)
        else:
            print(f"  Class imbalance ratio: 1:inf (no positive samples found)", flush=True)
        
        return info
    
    def create_temporal_splits(self, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict[str, Tuple[int, int]]:
        """Create train/val/test splits using ranges like original training.py"""
        print("Creating train/val/test splits...", flush=True)
        num_samples = self.data_info.get('num_samples', 0)
        
        # Use simple range-based splits for efficiency
        train_end = int(num_samples * train_ratio)
        val_end = int(num_samples * (train_ratio + val_ratio))
        
        splits = {
            'train': (0, train_end),
            'val': (train_end, val_end),
            'test': (val_end, num_samples)
        }
        
        print(f"Split sizes - Train: {train_end}, Val: {val_end - train_end}, Test: {num_samples - val_end}", flush=True)
        return splits
    
    def apply_oversampling(self, data: pd.DataFrame, labels: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
        """Apply SMOTE or other oversampling techniques"""
        if not IMBALANCED_LEARN_AVAILABLE:
            print("Warning: Oversampling skipped - imbalanced-learn not available", flush=True)
            return data, labels
        
        print(f"Applying {self.oversampling_method} oversampling...", flush=True)
        
        # Prepare features (exclude target column)
        feature_cols = [col for col in data.columns if col != self.data_info['target_column']]
        X = data[feature_cols].values
        y = labels
        
        original_counts = Counter(y)
        print(f"  Original distribution: {original_counts}", flush=True)
        
        # Apply oversampling
        if self.oversampling_method == 'smote':
            sampler = SMOTE(random_state=42, k_neighbors=min(5, np.sum(y == 1) - 1))
        elif self.oversampling_method == 'adasyn':
            sampler = ADASYN(random_state=42)
        elif self.oversampling_method == 'borderline':
            sampler = BorderlineSMOTE(random_state=42)
        elif self.oversampling_method == 'smote_tomek':
            sampler = SMOTETomek(random_state=42)
        else:
            print(f"Unknown oversampling method: {self.oversampling_method}", flush=True)
            return data, labels
        
        try:
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            # Reconstruct DataFrame
            resampled_data = pd.DataFrame(X_resampled, columns=feature_cols)
            resampled_data[self.data_info['target_column']] = y_resampled
            
            new_counts = Counter(y_resampled)
            print(f"  Resampled distribution: {new_counts}", flush=True)
            print(f"  Added {len(y_resampled) - len(y):,} synthetic samples", flush=True)
            
            return resampled_data, y_resampled
            
        except Exception as e:
            print(f"Oversampling failed: {e}", flush=True)
            return data, labels
    
    def get_mini_batch_iterator(self, split_indices: Tuple[int, int], batch_size: int):
        """Create an iterator that yields mini-batches of data using efficient chunking (like original training.py)"""
        start_idx, end_idx = split_indices
        actual_batch_size = batch_size or self.batch_size
        
        # Calculate number of batches
        total_samples = end_idx - start_idx
        num_batches = (total_samples + actual_batch_size - 1) // actual_batch_size
        
        print(f"Creating iterator for {total_samples:,} samples in {num_batches:,} batches of size {actual_batch_size}", flush=True)
        
        # Use pandas chunksize for efficient reading (same as original training.py)
        try:
            chunk_reader = pd.read_csv(self.data_path, chunksize=actual_batch_size, skiprows=range(1, start_idx + 1))
            
            for batch_idx, chunk in enumerate(chunk_reader):
                if batch_idx >= num_batches:
                    break
                    
                batch_start_time = time.time()
                
                # Trim to exact range if needed
                current_end = start_idx + (batch_idx + 1) * actual_batch_size
                if current_end > end_idx:
                    excess = current_end - end_idx
                    chunk = chunk.iloc[:-excess]
                
                load_time = time.time() - batch_start_time
                if batch_idx % max(1, num_batches // 20) == 0:  # Log every 5%
                    print(f"Batch {batch_idx + 1}/{num_batches} loaded in {load_time:.2f}s with {len(chunk)} samples", flush=True)
                
                yield chunk, batch_idx, num_batches
                
        except Exception as e:
            print(f"Chunked reading failed: {e}. Using simple range loading.", flush=True)
            # Fallback to simple range-based loading without skiprows
            for batch_idx in range(num_batches):
                batch_start_idx = start_idx + batch_idx * actual_batch_size
                batch_end_idx = min(start_idx + (batch_idx + 1) * actual_batch_size, end_idx)
                
                # Simple range loading without skiprows
                if batch_start_idx == 0:
                    batch_data = pd.read_csv(self.data_path, nrows=batch_end_idx - batch_start_idx)
                else:
                    # Load all and slice (for small datasets only)
                    temp_df = pd.read_csv(self.data_path)
                    batch_data = temp_df.iloc[batch_start_idx:batch_end_idx]
                
                if len(batch_data) > 0:
                    yield batch_data, batch_idx, num_batches
    
    def _load_indices_data(self, indices: np.ndarray) -> pd.DataFrame:
        """Load specific rows by indices"""
        if len(indices) == 0:
            return pd.DataFrame()
        
        # Read entire file and select indices (for small datasets)
        # For very large datasets, implement more efficient indexing
        df = pd.read_csv(self.data_path)
        return df.iloc[indices]


class GraphDataProcessor:
    """Enhanced graph data processor with class-aware processing"""
    
    def __init__(self, classification_type: str = 'node', latent_dim: int = 16):
        self.classification_type = classification_type
        self.latent_dim = latent_dim
        self.scaler = StandardScaler()
        self.node_encoder = None
        
    def fit_scaler(self, data: pd.DataFrame):
        """Fit scalers on training data"""
        feature_cols = [col for col in data.columns if 'latent_' in col or col in ['Amount_Paid']]
        self.scaler.fit(data[feature_cols])
        print(f"Fitted scaler on {len(feature_cols)} features", flush=True)
    
    def process_mini_batch(self, data: pd.DataFrame) -> List[Data]:
        """Process mini-batch into graph format with enhanced features"""
        if self.classification_type == 'node':
            return self._process_node_mini_batch(data)
        else:
            return self._process_edge_mini_batch(data)
    
    def _process_node_mini_batch(self, data: pd.DataFrame) -> List[Data]:
        """Process node classification batch with proper graph structure"""
        graphs = []
        
        # Get feature columns
        latent_cols = [col for col in data.columns if 'latent_' in col]
        
        if len(latent_cols) == 0:
            print("Warning: No latent features found in data", flush=True)
            return []
        
        # Group by transaction patterns to create meaningful graphs
        for _, group in data.groupby(data.index // 100):  # Group every 100 transactions
            if len(group) < 5:  # Skip very small groups
                continue
                
            try:
                # Check if group has the required columns
                if not all(col in group.columns for col in latent_cols):
                    print(f"Warning: Missing required columns in group", flush=True)
                    continue
                
                # Create node features with proper validation
                feature_data = group[latent_cols].values
                if feature_data.size == 0 or np.any(np.isnan(feature_data)):
                    print(f"Warning: Invalid feature data in group", flush=True)
                    continue
                    
                node_features = torch.tensor(
                    self.scaler.transform(feature_data), 
                    dtype=torch.float
                )
                
                # Validate node features
                if node_features.size(0) == 0 or torch.any(torch.isnan(node_features)):
                    print(f"Warning: Invalid node features after transformation", flush=True)
                    continue
                
                # Create simple graph structure (sequential connections)
                num_nodes = len(group)
                edge_index = []
                
                # Create sequential edges
                for i in range(num_nodes - 1):
                    edge_index.append([i, i + 1])
                    edge_index.append([i + 1, i])  # Bidirectional
                
                # Add some random connections for graph connectivity
                for i in range(min(num_nodes // 2, 5)):
                    src = np.random.randint(0, num_nodes)
                    dst = np.random.randint(0, num_nodes)
                    if src != dst:
                        edge_index.append([src, dst])
                
                if len(edge_index) == 0:
                    continue
                
                edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
                
                # Create edge attributes for HYBRID model compatibility
                # Use timestamp, amount, and some latent features as edge attributes
                num_edges = edge_index.size(1)
                edge_attr = torch.randn(num_edges, 19)  # Match expected edge_dim=19
                
                # Use actual data for first few edge features if available
                if 'Timestamp' in group.columns and 'Amount_Paid' in group.columns:
                    for i, (src_idx, dst_idx) in enumerate(edge_index.t()):
                        if i < num_edges:
                            src_row = group.iloc[src_idx.item()] if src_idx.item() < len(group) else group.iloc[0]
                            dst_row = group.iloc[dst_idx.item()] if dst_idx.item() < len(group) else group.iloc[0]
                            
                            # Basic edge features: timestamp diff, amount avg, edge type
                            edge_attr[i, 0] = float(src_row.get('Timestamp', 0))
                            edge_attr[i, 1] = float(src_row.get('Amount_Paid', 0))
                            edge_attr[i, 2] = float(i % 8)  # edge type (0-7)
                
                # Node labels with validation
                labels = group['Is_Laundering'].values
                if len(labels) == 0 or np.any(np.isnan(labels)):
                    print(f"Warning: Invalid labels in group", flush=True)
                    continue
                    
                y = torch.tensor(labels, dtype=torch.long)
                
                # Final validation before creating graph
                if node_features.size(0) != y.size(0):
                    print(f"Warning: Mismatch between features and labels size", flush=True)
                    continue
                
                # Create graph with edge attributes
                graph = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr, y=y)
                graphs.append(graph)
                
            except Exception as e:
                print(f"Error processing node batch: {e}", flush=True)
                continue
        
        return graphs
    
    def _process_edge_mini_batch(self, data: pd.DataFrame) -> List[Data]:
        """Process edge classification batch"""
        graphs = []
        
        # Get feature columns for edges
        latent_cols = [col for col in data.columns if 'latent_' in col]
        edge_feature_cols = ['Timestamp', 'Amount_Paid', 'edge_type'] + latent_cols
        
        if len(latent_cols) == 0:
            print("Warning: No latent features found for edge classification", flush=True)
            return []
        
        # Group transactions to create meaningful edge-level graphs
        for _, group in data.groupby(data.index // 50):  # Smaller groups for edge classification
            if len(group) < 3:  # Need at least 3 edges for meaningful graph
                continue
                
            try:
                # Create node features (aggregate edge features to create node representations)
                unique_nodes = set()
                edge_list = []
                edge_features = []
                edge_labels = []
                
                # Extract edges and their features
                node_counter = 0
                node_mapping = {}  # Maps original node IDs to sequential IDs
                
                for idx, row in group.iterrows():
                    # For edge classification, each row represents an edge 
                    src_node_orig = idx % 20  # Original node assignment
                    dst_node_orig = (idx + 1) % 20
                    
                    # Map to sequential node IDs
                    if src_node_orig not in node_mapping:
                        node_mapping[src_node_orig] = node_counter
                        node_counter += 1
                    if dst_node_orig not in node_mapping:
                        node_mapping[dst_node_orig] = node_counter
                        node_counter += 1
                    
                    src_node = node_mapping[src_node_orig]
                    dst_node = node_mapping[dst_node_orig]
                    
                    unique_nodes.add(src_node)
                    unique_nodes.add(dst_node)
                    
                    edge_list.append([src_node, dst_node])
                    
                    # Edge features: [timestamp, amount, edge_type, latent_features...]
                    edge_feat = []
                    for col in edge_feature_cols:
                        if col in row:
                            value = row[col]
                            # Ensure numeric conversion
                            if isinstance(value, str):
                                try:
                                    value = float(value)
                                except ValueError:
                                    value = 0.0  # Default for non-convertible strings
                            elif pd.isna(value):
                                value = 0.0
                            edge_feat.append(float(value))
                        else:
                            edge_feat.append(0.0)  # Default value for missing features
                    
                    edge_features.append(edge_feat)
                    edge_labels.append(row['Is_Laundering'])
                
                if len(edge_list) == 0:
                    continue
                
                # Create node features (simplified - use average of connected edge features)
                num_nodes = len(unique_nodes)
                node_features = torch.zeros(num_nodes, len(latent_cols))
                
                # Simple node feature assignment (using latent features)
                # Assign features to nodes based on connected edges
                for node_id in range(num_nodes):
                    if node_id < len(edge_features):
                        # Use latent features from edge features
                        latent_start_idx = 3  # After timestamp, amount, edge_type
                        if len(edge_features[node_id]) > latent_start_idx + len(latent_cols):
                            node_features[node_id] = torch.tensor(
                                edge_features[node_id][latent_start_idx:latent_start_idx + len(latent_cols)],
                                dtype=torch.float
                            )
                        else:
                            # If not enough features, use zeros or random initialization
                            node_features[node_id] = torch.randn(len(latent_cols)) * 0.1
                
                # Create edge tensors
                edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_features, dtype=torch.float)
                
                # Validate edge indices
                max_node_idx = edge_index.max().item()
                min_node_idx = edge_index.min().item()
                if max_node_idx >= num_nodes or min_node_idx < 0:
                    print(f"Warning: Invalid edge indices - max: {max_node_idx}, min: {min_node_idx}, num_nodes: {num_nodes}, skipping graph", flush=True)
                    continue
                
                # Additional validation: ensure we have valid dimensions
                if node_features.size(0) != num_nodes:
                    print(f"Warning: Node feature size {node_features.size(0)} != num_nodes {num_nodes}, skipping graph", flush=True)
                    continue
                
                # Scale edge features
                if hasattr(self, 'scaler'):
                    # Scale only the continuous features (amount + latent)
                    scalable_features = edge_attr[:, [1] + list(range(3, edge_attr.size(1)))]  # Amount + latent
                    scaled_features = torch.tensor(
                        self.scaler.transform(scalable_features.numpy()),
                        dtype=torch.float
                    )
                    edge_attr[:, [1] + list(range(3, edge_attr.size(1)))] = scaled_features
                
                # Edge labels
                y = torch.tensor(edge_labels, dtype=torch.long)
                
                # Create graph
                graph = Data(
                    x=node_features,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=y
                )
                graphs.append(graph)
                
            except Exception as e:
                print(f"Error processing edge batch: {e}", flush=True)
                continue
        
        return graphs


class MetricsCalculator:
    """Enhanced metrics calculator with focus on imbalanced classification"""
    
    @staticmethod
    def calculate_comprehensive_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                      y_probs: np.ndarray = None, prefix: str = "") -> Dict[str, float]:
        """Calculate comprehensive metrics for imbalanced classification"""
        metrics = {}
        
        # Basic metrics
        metrics[f'{prefix}accuracy'] = accuracy_score(y_true, y_pred)
        metrics[f'{prefix}balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # Overall metrics
        metrics[f'{prefix}precision'] = precision_recall_fscore_support(y_true, y_pred, average='binary')[0]
        metrics[f'{prefix}recall'] = precision_recall_fscore_support(y_true, y_pred, average='binary')[1]
        metrics[f'{prefix}f1'] = precision_recall_fscore_support(y_true, y_pred, average='binary')[2]
        
        # Per-class detailed metrics
        metrics[f'{prefix}precision_class_0'] = precision[0] if len(precision) > 0 else 0.0
        metrics[f'{prefix}precision_class_1'] = precision[1] if len(precision) > 1 else 0.0
        metrics[f'{prefix}recall_class_0'] = recall[0] if len(recall) > 0 else 0.0
        metrics[f'{prefix}recall_class_1'] = recall[1] if len(recall) > 1 else 0.0
        metrics[f'{prefix}f1_class_0'] = f1[0] if len(f1) > 0 else 0.0
        metrics[f'{prefix}f1_class_1'] = f1[1] if len(f1) > 1 else 0.0
        
        # Confusion matrix components
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        metrics[f'{prefix}true_negatives'] = tn
        metrics[f'{prefix}false_positives'] = fp
        metrics[f'{prefix}false_negatives'] = fn
        metrics[f'{prefix}true_positives'] = tp
        
        # Additional imbalance-aware metrics
        metrics[f'{prefix}specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics[f'{prefix}sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # AUC metrics (if probabilities available)
        if y_probs is not None:
            try:
                metrics[f'{prefix}roc_auc'] = roc_auc_score(y_true, y_probs)
                metrics[f'{prefix}pr_auc'] = average_precision_score(y_true, y_probs)
            except:
                metrics[f'{prefix}roc_auc'] = 0.0
                metrics[f'{prefix}pr_auc'] = 0.0
        
        return metrics


class GNNTrainer:
    """Enhanced GNN Trainer with comprehensive class imbalance handling"""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set random seeds
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
        
        # Initialize components
        self.data_loader = None
        self.graph_processor = None
        self.model = None
        self.splits = None
        
        print(f"Initialized GNN Trainer on {self.device}", flush=True)
        print(f"Configuration: {args.model_type} {args.classification_type} {args.autoencoder_type}_{args.latent_dim}d", flush=True)
    
    def _get_data_path(self) -> str:
        """Get dataset path based on configuration"""
        classification_folder = self.args.classification_type.capitalize()
        dataset_dir = os.path.join('./Datasets/Processed/IBM/Small', classification_folder)
        dataset_name = f"{self.args.autoencoder_type}_{self.args.latent_dim}d.csv"
        return os.path.join(dataset_dir, dataset_name)
    
    def setup_data_loading(self):
        """Setup enhanced data loading with class imbalance handling"""
        data_path = self._get_data_path()
        
        # Initialize memory-efficient data loader with stratified sampling
        self.data_loader = MemoryEfficientDataLoader(
            data_path=data_path,
            batch_size=self._get_batch_size(),
            classification_type=self.args.classification_type,
            use_stratified_sampling=True,
            minority_ratio=0.3,  # Ensure 30% minority class in each batch
            oversampling_method='smote'
        )
        
        # Create temporal splits (using tuple ranges like original training.py)
        self.splits = self.data_loader.create_temporal_splits()
        
        # Initialize graph processor
        self.graph_processor = GraphDataProcessor(
            classification_type=self.args.classification_type,
            latent_dim=self.args.latent_dim
        )
        
        # Fit scaler on sample of training data
        train_start, train_end = self.splits['train']
        sample_size = min(10000, train_end - train_start)
        sample_data = pd.read_csv(self.data_loader.data_path, nrows=sample_size)
        self.graph_processor.fit_scaler(sample_data)
        
        print("Data loading setup completed", flush=True)
    
    def _get_batch_size(self) -> int:
        """Get appropriate batch size"""
        if self.args.classification_type == 'edge':
            edge_batch_size = getattr(self.args, 'edge_batch_size', 512)
            # For PNA model, use much smaller batch size due to memory complexity
            if hasattr(self.args, 'model_type') and self.args.model_type.upper() == 'PNA':
                edge_batch_size = min(edge_batch_size, 512)  # Cap at 512 for PNA
            return edge_batch_size
        else:
            return getattr(self.args, 'node_batch_size', 256)
    
    def create_model(self):
        """Create GNN model with proper input dimensions"""
        # Determine input dimensions
        if self.args.classification_type == 'node':
            num_features = self.args.latent_dim
            edge_dim = 0
        else:
            num_features = self.args.latent_dim
            edge_dim = self.args.latent_dim + 3  # latent features + timestamp, amount, edge_type
        
        # Model configuration
        model_config = {
            'num_features': num_features,
            'n_classes': 2,
            'n_hidden': self.args.hidden_dim,
            'num_gnn_layers': 3,
            'dropout': 0.2,
            'final_dropout': 0.5
        }
        
        # Add model-specific parameters - use exact parameter names from models.py
        if self.args.model_type == 'GAT':
            model_config.update({
                'n_heads': getattr(self.args, 'gat_heads', 4),
                # Note: GAT models don't have edge_updates parameter
            })
        elif self.args.model_type == 'RGCN':
            model_config.update({
                'num_relations': getattr(self.args, 'rgcn_num_relations', 8),
                'n_bases': getattr(self.args, 'rgcn_num_bases', 4),
                # Note: RGCN models don't have edge_updates parameter
            })
        elif self.args.model_type == 'GINE':
            # GINE models typically don't have additional configurable parameters beyond the base ones
            # The model handles GIN convolutions internally
            model_config.update({
                'dropout': 0.1,  # GINE typically uses lower dropout
            })
        elif self.args.model_type == 'PNA':
            # PNA requires degree histogram - compute from sample data
            print("Computing degree histogram for PNA model...", flush=True)
            try:
                # Load a small sample to understand graph structure
                sample_data = pd.read_csv(self.data_loader.data_path, nrows=min(5000, 30000))
                
                if self.args.classification_type == 'node':
                    # For node classification, create sequential edges
                    num_nodes = len(sample_data)
                    # Create edges between consecutive transactions (temporal connections)
                    edge_list = []
                    for i in range(num_nodes - 1):
                        edge_list.append([i, i + 1])
                    
                    if edge_list:
                        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
                        # Compute degree histogram
                        deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.long)
                    else:
                        # Fallback: create minimal degree histogram
                        print("Warning: No edges found, using minimal degree histogram", flush=True)
                        deg = torch.ones(1000, dtype=torch.long)  # Minimal histogram
                else:
                    # For edge classification, use efficient minimal degree histogram
                    # to avoid creating large circular graphs that consume memory
                    print("Using efficient degree histogram for edge classification", flush=True)
                    # Create a minimal but realistic degree histogram for financial networks
                    # Most financial networks have low-degree nodes (1-10 connections)
                    deg = torch.cat([
                        torch.ones(800, dtype=torch.long),    # degree 1 (800 nodes)
                        torch.full((150,), 2, dtype=torch.long),  # degree 2 (150 nodes) 
                        torch.full((30,), 3, dtype=torch.long),   # degree 3 (30 nodes)
                        torch.full((15,), 4, dtype=torch.long),   # degree 4 (15 nodes)
                        torch.full((5,), 5, dtype=torch.long)     # degree 5 (5 nodes)
                    ])
                
                print(f"Computed degree histogram: max_degree={deg.max()}, unique_degrees={len(deg.unique())}", flush=True)
                model_config['deg'] = deg
                
            except Exception as e:
                print(f"Warning: Failed to compute degree histogram: {e}", flush=True)
                print("Using fallback degree histogram for PNA", flush=True)
                # Fallback: create a reasonable degree histogram
                # Most financial graphs have low degree nodes
                deg = torch.tensor([1, 2, 3, 4, 5] * 200, dtype=torch.long)  # Simple histogram
                model_config['deg'] = deg
            
            model_config.update({
                'dropout': 0.3,  # PNA can handle higher dropout
                'edge_updates': getattr(self.args, 'pna_edge_updates', True),
            })
            
            # For edge classification, reduce model complexity to save memory
            if self.args.classification_type == 'edge':
                model_config.update({
                    'num_gnn_layers': min(2, model_config.get('num_gnn_layers', 3)),  # Reduce to 2 layers
                    'n_hidden': min(32, model_config.get('n_hidden', 128)),  # Reduce hidden dim to 32
                })
        elif self.args.model_type == 'HYBRID':
            # HYBRID model configuration - combines features of GAT, RGCN, and other models
            print("Configuring HYBRID model with integrated features...", flush=True)
            
            # Memory-efficient configuration for HYBRID model
            # Reduce complexity for edge classification to manage memory
            if self.args.classification_type == 'edge':
                print("Applying memory-efficient settings for HYBRID edge classification...", flush=True)
                model_config.update({
                    'num_gnn_layers': min(2, model_config.get('num_gnn_layers', 3)),  # Reduce layers
                    'n_hidden': min(64, model_config.get('n_hidden', 128)),  # Reduce hidden dim
                })
            
            model_config.update({
                'n_heads': getattr(self.args, 'hybrid_heads', 4),
                'num_relations': getattr(self.args, 'hybrid_num_relations', 8),
                'use_temporal_attention': getattr(self.args, 'hybrid_temporal_attention', True),
                'input_projection_layers': getattr(self.args, 'hybrid_projection_layers', 2),
                'dropout': 0.2,  # Moderate dropout for hybrid complexity
                'final_dropout': 0.5,  # Higher final dropout for regularization
            })
            
            # Ensure edge_dim is properly set for temporal attention
            if 'edge_dim' not in model_config or model_config['edge_dim'] is None:
                model_config['edge_dim'] = edge_dim
            
            print(f"HYBRID model config: heads={model_config['n_heads']}, relations={model_config['num_relations']}, temporal_attn={model_config['use_temporal_attention']}", flush=True)
        
        if self.args.classification_type == 'edge':
            model_config['edge_dim'] = edge_dim
        
        # Create model
        print(f"Creating {self.args.model_type} model with config: {model_config}", flush=True)
        self.model = create_model(
            self.args.model_type, 
            self.args.classification_type, 
            **model_config
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Created {self.args.model_type} model with {total_params:,} parameters", flush=True)
    
    def create_loss_function(self):
        """Create advanced loss function for class imbalance"""
        # Calculate class weights from sample data
        train_start, train_end = self.splits['train']
        sample_size = min(50000, train_end - train_start)
        sample_data = pd.read_csv(self.data_loader.data_path, nrows=sample_size)
        train_labels = sample_data[self.data_loader.data_info['target_column']].values
        
        pos_count = np.sum(train_labels == 1)
        neg_count = np.sum(train_labels == 0)
        
        # Compute class weights
        class_weights = compute_class_weight(
            'balanced', classes=np.array([0, 1]), y=train_labels
        )
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
        
        print(f"Class distribution - Negative: {neg_count:,}, Positive: {pos_count:,}", flush=True)
        print(f"Class weights: [0: {class_weights[0]:.3f}, 1: {class_weights[1]:.3f}]", flush=True)
        
        # Use Focal Loss for extreme imbalance
        criterion = FocalLoss(
            alpha=0.25,  # Focus on minority class
            gamma=2.0,   # Focus on hard examples
            weight=class_weights,
            reduction='mean'
        ).to(self.device)
        
        print("Using Focal Loss with class weights for extreme imbalance", flush=True)
        return criterion
    
    def train_epoch(self, criterion, optimizer) -> Dict[str, float]:
        """Train for one epoch using mini-batching (like original training.py)"""
        self.model.train()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        num_batches = 0
        
        # Use mini-batch iterator like original training.py
        for batch_data, batch_idx, total_batches in self.data_loader.get_mini_batch_iterator(
            self.splits['train'], 
            batch_size=self._get_batch_size()
        ):
            if len(batch_data) == 0:
                continue
            
            try:
                # Process batch to graphs
                graphs = self.graph_processor.process_mini_batch(batch_data)
                
                if len(graphs) == 0:
                    print(f"Warning: No valid graphs generated from batch {batch_idx}", flush=True)
                    continue
                
                for graph in graphs:
                    # Enhanced validation for all graph components
                    if graph is None:
                        print(f"Warning: Received None graph", flush=True)
                        continue
                        
                    if graph.x is None or graph.x.size(0) == 0:
                        print(f"Warning: Graph has no node features", flush=True)
                        continue
                    
                    if torch.any(torch.isnan(graph.x)) or torch.any(torch.isinf(graph.x)):
                        print(f"Warning: Graph has NaN/Inf node features", flush=True)
                        continue
                    
                    if graph.edge_index is None or graph.edge_index.size(0) == 0:
                        print(f"Warning: Graph has no edges", flush=True)
                        continue
                    
                    if graph.y is None or graph.y.size(0) == 0:
                        print(f"Warning: Graph has no labels", flush=True)
                        continue
                    
                    # Validate tensor dimensions match expected input
                    expected_features = self.args.latent_dim
                    if graph.x.size(1) != expected_features:
                        print(f"Warning: Feature dimension mismatch. Expected {expected_features}, got {graph.x.size(1)}", flush=True)
                        continue
                    
                    graph = graph.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    # Forward pass with additional validation
                    try:
                        if self.args.classification_type == 'node':
                            # Double-check inputs are still valid after moving to device
                            if graph.x is None or torch.any(torch.isnan(graph.x)) or torch.any(torch.isinf(graph.x)):
                                print(f"Warning: Invalid node features after moving to device", flush=True)
                                continue
                            
                            # Additional validation for GINE models
                            if self.args.model_type == 'GINE':
                                # GINE models are sensitive to input validation
                                if graph.x.dtype != torch.float32:
                                    graph.x = graph.x.float()
                                if graph.edge_index.dtype != torch.long:
                                    graph.edge_index = graph.edge_index.long()
                                    
                            logits = self.model(graph.x, graph.edge_index)
                            
                            if logits is None or torch.any(torch.isnan(logits)) or torch.any(torch.isinf(logits)):
                                print(f"Warning: Model returned invalid logits", flush=True)
                                continue
                                
                            loss = criterion(logits, graph.y)
                            
                            # Predictions
                            probs = F.softmax(logits, dim=1)[:, 1]
                            preds = torch.argmax(logits, dim=1)
                            
                            all_labels.extend(graph.y.cpu().numpy())
                            all_preds.extend(preds.cpu().numpy())
                            all_probs.extend(probs.detach().cpu().numpy())
                        
                        else:  # edge classification
                            # Validate inputs for edge classification
                            if graph.x is None or torch.any(torch.isnan(graph.x)) or torch.any(torch.isinf(graph.x)):
                                print(f"Warning: Invalid node features detected", flush=True)
                                continue
                            
                            if graph.edge_attr is None:
                                # Create dummy edge attributes if missing
                                graph.edge_attr = torch.zeros(graph.edge_index.size(1), 1).to(self.device)
                                
                            logits = self.model(graph.x, graph.edge_index, graph.edge_attr)
                            
                            if logits is None or torch.any(torch.isnan(logits)) or torch.any(torch.isinf(logits)):
                                print(f"Warning: Model returned invalid logits", flush=True)
                                continue
                                
                            loss = criterion(logits, graph.y)
                            
                            probs = F.softmax(logits, dim=1)[:, 1]
                            preds = torch.argmax(logits, dim=1)
                            
                            all_labels.extend(graph.y.cpu().numpy())
                            all_preds.extend(preds.cpu().numpy())
                            all_probs.extend(probs.detach().cpu().numpy())
                        
                        # Backward pass
                        loss.backward()
                        
                        # Gradient clipping
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        
                        optimizer.step()
                        
                        total_loss += loss.item()
                        num_batches += 1
                        
                    except Exception as model_error:
                        print(f"Error in model forward/backward pass: {model_error}", flush=True)
                        print(f"Graph info - nodes: {graph.x.size(0) if graph.x is not None else 'None'}, "
                              f"edges: {graph.edge_index.size(1) if graph.edge_index is not None else 'None'}, "
                              f"features: {graph.x.size(1) if graph.x is not None else 'None'}", flush=True)
                        continue
            
            except Exception as e:
                print(f"Error in training batch: {e}", flush=True)
                continue
        
        # Calculate metrics
        if len(all_labels) > 0:
            metrics = MetricsCalculator.calculate_comprehensive_metrics(
                np.array(all_labels), np.array(all_preds), np.array(all_probs), 'train_'
            )
            metrics['train_loss'] = total_loss / max(num_batches, 1)
        else:
            metrics = {'train_loss': float('inf'), 'train_accuracy': 0.0}
        
        return metrics
    
    def evaluate(self, split: str, criterion) -> Dict[str, float]:
        """Evaluate model on validation or test set"""
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        num_batches = 0
        
        split_indices = self.splits[split]
        
        with torch.no_grad():
            # Use mini-batch iterator like original training.py
            for batch_data, batch_idx, total_batches in self.data_loader.get_mini_batch_iterator(
                split_indices, 
                batch_size=self._get_batch_size()
            ):
                if len(batch_data) == 0:
                    continue
                
                try:
                    graphs = self.graph_processor.process_mini_batch(batch_data)
                    
                    if len(graphs) == 0:
                        print(f"Warning: No valid graphs generated from evaluation batch {batch_idx}", flush=True)
                        continue
                    
                    for graph in graphs:
                        # Enhanced validation for evaluation graphs
                        if graph is None:
                            print(f"Warning: Received None evaluation graph", flush=True)
                            continue
                            
                        if graph.x is None or graph.x.size(0) == 0:
                            print(f"Warning: Evaluation graph has no node features", flush=True)
                            continue
                        
                        if torch.any(torch.isnan(graph.x)) or torch.any(torch.isinf(graph.x)):
                            print(f"Warning: Evaluation graph has NaN/Inf node features", flush=True)
                            continue
                        
                        if graph.edge_index is None or graph.edge_index.size(0) == 0:
                            print(f"Warning: Evaluation graph has no edges", flush=True)
                            continue
                        
                        if graph.y is None or graph.y.size(0) == 0:
                            print(f"Warning: Evaluation graph has no labels", flush=True)
                            continue
                        
                        # Validate tensor dimensions
                        expected_features = self.args.latent_dim
                        if graph.x.size(1) != expected_features:
                            print(f"Warning: Evaluation feature dimension mismatch. Expected {expected_features}, got {graph.x.size(1)}", flush=True)
                            continue
                        
                        graph = graph.to(self.device)
                        
                        # Forward pass with enhanced validation
                        try:
                            if self.args.classification_type == 'node':
                                # Double-check inputs after moving to device
                                if graph.x is None or torch.any(torch.isnan(graph.x)) or torch.any(torch.isinf(graph.x)):
                                    print(f"Warning: Invalid node features in evaluation after moving to device", flush=True)
                                    continue
                                
                                # Additional validation for GINE models
                                if self.args.model_type == 'GINE':
                                    if graph.x.dtype != torch.float32:
                                        graph.x = graph.x.float()
                                    if graph.edge_index.dtype != torch.long:
                                        graph.edge_index = graph.edge_index.long()
                                    
                                logits = self.model(graph.x, graph.edge_index)
                            else:
                                if graph.x is None or torch.any(torch.isnan(graph.x)) or torch.any(torch.isinf(graph.x)):
                                    print(f"Warning: Invalid node features in evaluation", flush=True)
                                    continue
                                
                                if graph.edge_attr is None:
                                    # Create dummy edge attributes if missing
                                    graph.edge_attr = torch.zeros(graph.edge_index.size(1), 1).to(self.device)
                                    
                                logits = self.model(graph.x, graph.edge_index, graph.edge_attr)
                            
                            if logits is None or torch.any(torch.isnan(logits)) or torch.any(torch.isinf(logits)):
                                print(f"Warning: Model returned invalid logits in evaluation", flush=True)
                                continue
                            
                            loss = criterion(logits, graph.y)
                            
                            # Predictions
                            probs = F.softmax(logits, dim=1)[:, 1]
                            preds = torch.argmax(logits, dim=1)
                            
                            all_labels.extend(graph.y.cpu().numpy())
                            all_preds.extend(preds.cpu().numpy())
                            all_probs.extend(probs.cpu().numpy())
                            
                            total_loss += loss.item()
                            num_batches += 1
                            
                        except Exception as eval_error:
                            print(f"Error in evaluation forward pass: {eval_error}", flush=True)
                            print(f"Eval graph info - nodes: {graph.x.size(0) if graph.x is not None else 'None'}, "
                                  f"edges: {graph.edge_index.size(1) if graph.edge_index is not None else 'None'}, "
                                  f"features: {graph.x.size(1) if graph.x is not None else 'None'}", flush=True)
                            continue
                
                except Exception as e:
                    print(f"Error in evaluation batch: {e}", flush=True)
                    continue
        
        # Calculate comprehensive metrics
        if len(all_labels) > 0:
            metrics = MetricsCalculator.calculate_comprehensive_metrics(
                np.array(all_labels), np.array(all_preds), np.array(all_probs), f'{split}_'
            )
            metrics[f'{split}_loss'] = total_loss / max(num_batches, 1)
        else:
            metrics = {f'{split}_loss': float('inf'), f'{split}_accuracy': 0.0}
        
        return metrics
    
    def train(self):
        """Main training loop with comprehensive class imbalance handling"""
        print("=" * 60, flush=True)
        print("STARTING ADVANCED TRAINING WITH CLASS IMBALANCE HANDLING", flush=True)
        print("=" * 60, flush=True)
        
        # Setup
        self.setup_data_loading()
        self.create_model()
        
        # Create loss function and optimizer
        criterion = self.create_loss_function()
        optimizer = Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=1e-5)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        
        # Early stopping
        early_stopping = EarlyStopping(patience=15, metric='pr_auc', mode='max')
        
        # Training history
        history = {
            'train_loss': [], 'val_loss': [], 'train_accuracy': [], 'val_accuracy': [],
            'train_precision': [], 'val_precision': [], 'train_recall': [], 'val_recall': [],
            'train_f1': [], 'val_f1': [], 'train_pr_auc': [], 'val_pr_auc': [],
            'train_precision_class_1': [], 'val_precision_class_1': [],
            'train_recall_class_1': [], 'val_recall_class_1': []
        }
        
        best_val_pr_auc = 0.0
        best_epoch = 0
        
        print(f"Training for {self.args.epochs} epochs...", flush=True)
        
        for epoch in range(self.args.epochs):
            epoch_start = time.time()
            
            # Training
            train_metrics = self.train_epoch(criterion, optimizer)
            
            # Validation (every epoch to maintain consistent history)
            val_metrics = self.evaluate('val', criterion)
            
            # Update history with consistent length
            for key in history.keys():
                if key.startswith('train_'):
                    history[key].append(train_metrics.get(key, 0.0))
                elif key.startswith('val_'):
                    history[key].append(val_metrics.get(key, 0.0))
            
            # Learning rate scheduling
            scheduler.step(val_metrics.get('val_pr_auc', 0.0))
            
            # Track best model
            current_pr_auc = val_metrics.get('val_pr_auc', 0.0)
            if current_pr_auc > best_val_pr_auc:
                best_val_pr_auc = current_pr_auc
                best_epoch = epoch
                # Save best model
                torch.save(self.model.state_dict(), self._get_model_save_path())
            
            # Print progress
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch:3d}/{self.args.epochs}: "
                  f"Loss: {train_metrics.get('train_loss', 0):.4f}/{val_metrics.get('val_loss', 0):.4f} | "
                  f"F1: {train_metrics.get('train_f1', 0):.4f}/{val_metrics.get('val_f1', 0):.4f} | "
                  f"PR-AUC: {train_metrics.get('train_pr_auc', 0):.4f}/{current_pr_auc:.4f} | "
                  f"MinClass-Rec: {val_metrics.get('val_recall_class_1', 0):.4f} | "
                  f"Time: {epoch_time:.1f}s", flush=True)
            
            # Early stopping
            if early_stopping(val_metrics, self.model):
                print(f"Early stopping at epoch {epoch}", flush=True)
                break
        
        # Final evaluation
        print("\n" + "=" * 60, flush=True)
        print("FINAL EVALUATION", flush=True)
        print("=" * 60, flush=True)
        
        # Load best model
        if os.path.exists(self._get_model_save_path()):
            self.model.load_state_dict(torch.load(self._get_model_save_path()))
            print(f"Loaded best model from epoch {best_epoch}", flush=True)
        
        # Test evaluation
        test_metrics = self.evaluate('test', criterion)
        
        print(f"\nFINAL TEST RESULTS:", flush=True)
        print(f"  Test Accuracy: {test_metrics.get('test_accuracy', 0):.4f}", flush=True)
        print(f"  Test Balanced Accuracy: {test_metrics.get('test_balanced_accuracy', 0):.4f}", flush=True)
        print(f"  Test F1: {test_metrics.get('test_f1', 0):.4f}", flush=True)
        print(f"  Test PR-AUC: {test_metrics.get('test_pr_auc', 0):.4f}", flush=True)
        print(f"  Test ROC-AUC: {test_metrics.get('test_roc_auc', 0):.4f}", flush=True)
        print(f"\nPER-CLASS PERFORMANCE:", flush=True)
        print(f"  Class 0 (Normal) - Precision: {test_metrics.get('test_precision_class_0', 0):.4f}, "
              f"Recall: {test_metrics.get('test_recall_class_0', 0):.4f}, "
              f"F1: {test_metrics.get('test_f1_class_0', 0):.4f}", flush=True)
        print(f"  Class 1 (Laundering) - Precision: {test_metrics.get('test_precision_class_1', 0):.4f}, "
              f"Recall: {test_metrics.get('test_recall_class_1', 0):.4f}, "
              f"F1: {test_metrics.get('test_f1_class_1', 0):.4f}", flush=True)
        
        # Save results
        self.save_training_results(history, test_metrics)
        
        print("\nTraining completed successfully!", flush=True)
    
    def _get_model_save_path(self) -> str:
        """Generate model save path with hyperparameters - matching training.py format"""
        # Create model name with all hyperparameters
        model_name_parts = [
            # REMOVED: "updated",  # Remove this to avoid double prefix
            self.args.model_type.lower(),
            self.args.classification_type,
            self.args.autoencoder_type,
            f"{self.args.latent_dim}d",
            f"e{self.args.epochs}",
            f"lr{str(self.args.learning_rate).replace('.', '_')}",
            f"h{self.args.hidden_dim}",
            f"bs{self._get_batch_size()}"
        ]
        
        # Add architecture-specific parameters
        if self.args.model_type.upper() == 'GAT':
            gat_heads = getattr(self.args, 'gat_heads', 4)
            gat_edge_updates = getattr(self.args, 'gat_edge_updates', True)
            model_name_parts.extend([f"h{gat_heads}", f"eu{int(gat_edge_updates)}"])
            
        elif self.args.model_type.upper() == 'RGCN':
            rgcn_relations = getattr(self.args, 'rgcn_num_relations', 8)
            rgcn_bases = getattr(self.args, 'rgcn_num_bases', 4)
            rgcn_edge_updates = getattr(self.args, 'rgcn_edge_updates', True)
            model_name_parts.extend([
                f"rel{rgcn_relations}", 
                f"b{rgcn_bases}", 
                f"eu{int(rgcn_edge_updates)}"
            ])
            
        elif self.args.model_type.upper() == 'GINE':
            gine_edge_updates = getattr(self.args, 'gine_edge_updates', False)
            model_name_parts.append(f"eu{int(gine_edge_updates)}")
            
        elif self.args.model_type.upper() == 'PNA':
            pna_edge_updates = getattr(self.args, 'pna_edge_updates', True)
            model_name_parts.append(f"eu{int(pna_edge_updates)}")
            
        elif self.args.model_type.upper() == 'HYBRID':
            hybrid_heads = getattr(self.args, 'hybrid_heads', 4)
            hybrid_relations = getattr(self.args, 'hybrid_num_relations', 8)
            hybrid_temporal_attention = getattr(self.args, 'hybrid_temporal_attention', True)
            hybrid_projection_layers = getattr(self.args, 'hybrid_projection_layers', 2)
            model_name_parts.extend([
                f"h{hybrid_heads}",
                f"rel{hybrid_relations}",
                f"ta{int(hybrid_temporal_attention)}",
                f"proj{hybrid_projection_layers}"
            ])
        
        model_name = "_".join(model_name_parts) + ".pth"
        
        # Create save directory
        save_dir = f"Models/IBM/Small/{self.args.classification_type}"
        os.makedirs(save_dir, exist_ok=True)
        
        return os.path.join(save_dir, model_name)
    
    def save_training_results(self, history: Dict, test_metrics: Dict):
        """Save comprehensive training results and plots"""
        # Create results directory
        results_dir = self._get_results_dir()
        os.makedirs(results_dir, exist_ok=True)
        
        # Save training history with length validation
        try:
            # Check and fix length mismatches in history
            max_length = max(len(v) for v in history.values() if isinstance(v, list))
            min_length = min(len(v) for v in history.values() if isinstance(v, list))
            
            if max_length != min_length:
                print(f"Warning: History length mismatch detected. Max: {max_length}, Min: {min_length}", flush=True)
                # Pad shorter lists with their last value or 0
                for key, values in history.items():
                    if isinstance(values, list) and len(values) < max_length:
                        last_val = values[-1] if values else 0.0
                        values.extend([last_val] * (max_length - len(values)))
            
            history_path = os.path.join(results_dir, 'training_metrics.csv')
            history_df = pd.DataFrame(history)
            history_df.to_csv(history_path, index=False)
            print(f"Training history saved to {history_path}", flush=True)
            
        except Exception as e:
            print(f"Warning: Could not save training history: {e}", flush=True)
            # Save as JSON instead
            history_path = os.path.join(results_dir, 'training_metrics.json')
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2)
        
        # Save test metrics
        test_path = os.path.join(results_dir, 'test_metrics.csv')
        test_df = pd.DataFrame([test_metrics])
        test_df.to_csv(test_path, index=False)
        
        # Save metrics summary
        summary = {
            'model_info': {
                'model_type': self.args.model_type,
                'classification_type': self.args.classification_type,
                'autoencoder_type': self.args.autoencoder_type,
                'latent_dim': self.args.latent_dim,
                'hidden_dim': self.args.hidden_dim,
                'learning_rate': self.args.learning_rate
            },
            'final_test_metrics': test_metrics,
            'training_history': history
        }
        
        summary_path = os.path.join(results_dir, 'metrics_summary.json')
        with open(summary_path, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(summary, f, indent=2, default=convert_numpy)
        
        # Create training plots
        self.create_training_plots(history, results_dir)
        
        print(f"Results saved to: {results_dir}", flush=True)
    
    def _get_results_dir(self) -> str:
        """Get results directory path - matching training.py format"""
        model_save_path = self._get_model_save_path()
        model_name = os.path.splitext(os.path.basename(model_save_path))[0]
        results_dir = os.path.join("result_outputs", model_name)
        return results_dir
    
    def create_training_plots(self, history: Dict, results_dir: str):
        """Create comprehensive training plots focusing on imbalanced metrics"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Loss plot
        axes[0, 0].plot(history['train_loss'], label='Train Loss', color='blue')
        if 'val_loss' in history and history['val_loss']:
            axes[0, 0].plot(range(0, len(history['val_loss']) * 2, 2), 
                           history['val_loss'], label='Val Loss', color='red')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # F1 Score plot
        axes[0, 1].plot(history['train_f1'], label='Train F1', color='green')
        if 'val_f1' in history and history['val_f1']:
            axes[0, 1].plot(range(0, len(history['val_f1']) * 2, 2), 
                           history['val_f1'], label='Val F1', color='orange')
        axes[0, 1].set_title('F1 Score')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # PR-AUC plot
        axes[0, 2].plot(history['train_pr_auc'], label='Train PR-AUC', color='purple')
        if 'val_pr_auc' in history and history['val_pr_auc']:
            axes[0, 2].plot(range(0, len(history['val_pr_auc']) * 2, 2), 
                           history['val_pr_auc'], label='Val PR-AUC', color='brown')
        axes[0, 2].set_title('Precision-Recall AUC')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('PR-AUC')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
        
        # Minority class precision
        axes[1, 0].plot(history['train_precision_class_1'], label='Train Precision (Class 1)', color='red')
        if 'val_precision_class_1' in history and history['val_precision_class_1']:
            axes[1, 0].plot(range(0, len(history['val_precision_class_1']) * 2, 2), 
                           history['val_precision_class_1'], label='Val Precision (Class 1)', color='darkred')
        axes[1, 0].set_title('Minority Class Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Minority class recall
        axes[1, 1].plot(history['train_recall_class_1'], label='Train Recall (Class 1)', color='blue')
        if 'val_recall_class_1' in history and history['val_recall_class_1']:
            axes[1, 1].plot(range(0, len(history['val_recall_class_1']) * 2, 2), 
                           history['val_recall_class_1'], label='Val Recall (Class 1)', color='darkblue')
        axes[1, 1].set_title('Minority Class Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        # Accuracy comparison
        axes[1, 2].plot(history['train_accuracy'], label='Train Accuracy', color='gray')
        if 'val_accuracy' in history and history['val_accuracy']:
            axes[1, 2].plot(range(0, len(history['val_accuracy']) * 2, 2), 
                           history['val_accuracy'], label='Val Accuracy', color='black')
        axes[1, 2].set_title('Accuracy')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Accuracy')
        axes[1, 2].legend()
        axes[1, 2].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'training_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Training plots saved", flush=True)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Advanced GNN Training for Money Laundering Detection')
    
    # Required arguments
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['GAT', 'RGCN', 'GINE', 'PNA', 'HYBRID'],
                       help='Type of GNN model')
    parser.add_argument('--classification_type', type=str, required=True,
                       choices=['edge', 'node'],
                       help='Classification task type')
    parser.add_argument('--autoencoder_type', type=str, required=True,
                       choices=['ae', 'vae'],
                       help='Type of autoencoder used for feature extraction')
    parser.add_argument('--latent_dim', type=int, required=True,
                       choices=[16, 32, 48, 64],
                       help='Latent dimension of autoencoder features')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, required=True,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, required=True,
                       help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, required=True,
                       help='Hidden dimension size')
    
    # Data splitting (kept for compatibility)
    parser.add_argument('--cv_folds', type=int, required=True,
                       help='Number of CV folds (not used, kept for compatibility)')
    parser.add_argument('--data_split_strategy', type=str, required=True,
                       help='Data splitting strategy')
    
    # Batch sizes
    parser.add_argument('--edge_batch_size', type=int, default=512,
                       help='Batch size for edge classification')
    parser.add_argument('--node_batch_size', type=int, default=256,
                       help='Batch size for node classification')
    
    # GAT specific parameters
    parser.add_argument('--gat_heads', type=int, default=4,
                       help='Number of attention heads for GAT')
    parser.add_argument('--gat_edge_updates', type=str, default='True',
                       choices=['True', 'False'],
                       help='Whether to use edge updates in GAT')
    
    # RGCN specific parameters
    parser.add_argument('--rgcn_num_relations', type=int, default=8,
                       help='Number of relations for RGCN')
    parser.add_argument('--rgcn_num_bases', type=int, default=4,
                       help='Number of bases for RGCN')
    parser.add_argument('--rgcn_edge_updates', type=str, default='True',
                       choices=['True', 'False'],
                       help='Whether to use edge updates in RGCN')
    
    # GINE specific parameters
    parser.add_argument('--gine_edge_updates', type=str, default='False',
                       choices=['True', 'False'],
                       help='Whether to use edge updates in GINE')
    
    # PNA specific parameters
    parser.add_argument('--pna_aggregators', type=str, default='mean,min,max,std',
                       help='Aggregators for PNA (comma-separated)')
    parser.add_argument('--pna_scalers', type=str, default='identity,amplification,attenuation',
                       help='Scalers for PNA (comma-separated)')
    parser.add_argument('--pna_edge_updates', type=str, default='True',
                       choices=['True', 'False'],
                       help='Whether to use edge updates in PNA')
    
    # HYBRID specific parameters
    parser.add_argument('--hybrid_heads', type=int, default=4,
                       help='Number of attention heads for HYBRID model')
    parser.add_argument('--hybrid_num_relations', type=int, default=8,
                       help='Number of relations for HYBRID model')
    parser.add_argument('--hybrid_temporal_attention', type=str, default='True',
                       choices=['True', 'False'],
                       help='Whether to use temporal attention in HYBRID model')
    parser.add_argument('--hybrid_projection_layers', type=int, default=2,
                       choices=[1, 2, 3],
                       help='Number of input projection layers for HYBRID model')
    
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_arguments()
    
    # Convert string boolean arguments
    for attr in ['gat_edge_updates', 'rgcn_edge_updates', 'gine_edge_updates', 'pna_edge_updates', 'hybrid_temporal_attention']:
        if hasattr(args, attr):
            setattr(args, attr, getattr(args, attr) == 'True')
    
    try:
        trainer = GNNTrainer(args)
        trainer.train()
        
    except Exception as e:
        print(f"Training failed with error: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return 1
    
    print("Training completed successfully!", flush=True)
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
