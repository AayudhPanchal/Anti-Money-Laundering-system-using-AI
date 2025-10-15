#!/usr/bin/env python3
"""
GNN Training Pipeline for Anti-Money Laundering Detection

This script trains GNN models on large-scale money laundering datasets with proper
memory management, temporal splits, and class imbalance handling.

Usage:
    python training.py --model_type GAT --classification_type edge --autoencoder_type ae --latent_dim 16
"""

import os
import sys
import argparse
import warnings
import gc
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, balanced_accuracy_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import models
from models import create_model

# Suppress warnings
warnings.filterwarnings('ignore')


class EarlyStopping:
    """Early stopping utility to prevent overfitting"""
    
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model)
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = val_score
            self.counter = 0
            self.save_checkpoint(model)
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()


class MemoryEfficientDataLoader:
    """Memory-efficient data loader for large datasets with mini-batching"""
    
    def __init__(self, data_path: str, batch_size: int = 1024, 
                 classification_type: str = 'edge', shuffle: bool = True,
                 temporal_split: bool = True):
        self.data_path = data_path
        self.batch_size = batch_size
        self.classification_type = classification_type
        self.shuffle = shuffle
        self.temporal_split = temporal_split
        
        # Load data info without loading full dataset
        self.data_info = self._get_data_info()
        
    def _get_data_info(self) -> Dict:
        """Get basic information about the dataset (FAST row count)"""
        # Read first few rows to understand structure
        sample_df = pd.read_csv(self.data_path, nrows=1000)

        # FAST row count (does not load data)
        with open(self.data_path, 'r') as f:
            num_samples = sum(1 for _ in f) - 1  # subtract header

        info = {
            'num_samples': num_samples,
            'columns': sample_df.columns.tolist(),
            'has_timestamp': 'Timestamp' in sample_df.columns,
            'node_columns': [col for col in sample_df.columns if 'latent_' in col],
            'edge_feature_columns': ['Timestamp', 'Amount_Paid', 'edge_type'] + 
                                   [col for col in sample_df.columns if 'latent_' in col],
            'target_column': 'Is_Laundering'
        }

        print(f"Dataset info: {info['num_samples']} samples, "
                    f"{len(info['node_columns'])} node features, "
                    f"classification_type: {self.classification_type}", flush=True)

        return info
    
    def create_temporal_splits(self, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict[str, Tuple[int, int]]:
        """Create train/val/test splits. For node classification, always use random splits."""
        print("Creating train/val/test splits...", flush=True)
        num_samples = self.data_info.get('num_samples', 0)
        if self.classification_type == 'node':
            # Always use random splits for node classification
            train_end = int(num_samples * train_ratio)
            val_end = int(num_samples * (train_ratio + val_ratio))
            splits = {
                'train': (0, train_end),
                'val': (train_end, val_end),
                'test': (val_end, num_samples)
            }
            print(f"Random split sizes (node) - Train: {train_end}, Val: {val_end - train_end}, Test: {num_samples - val_end}", flush=True)
            return splits
        # For edge classification, use temporal split if possible
        columns = self.data_info.get('columns', [])
        if 'Timestamp' in columns:
            try:
                df_time = pd.read_csv(self.data_path, usecols=['Timestamp'])
                df_time['Timestamp'] = pd.to_datetime(df_time['Timestamp'])
                df_time = df_time.sort_values('Timestamp')
                n_samples = len(df_time)
                train_end = int(n_samples * train_ratio)
                val_end = int(n_samples * (train_ratio + val_ratio))
                splits = {
                    'train': (0, train_end),
                    'val': (train_end, val_end),
                    'test': (val_end, n_samples)
                }
                print(f"Split sizes - Train: {train_end}, Val: {val_end - train_end}, Test: {n_samples - val_end}", flush=True)
                return splits
            except Exception as e:
                print(f"Failed temporal split: {e}. Falling back to random split.", flush=True)
        # Fallback: random split
        train_end = int(num_samples * train_ratio)
        val_end = int(num_samples * (train_ratio + val_ratio))
        splits = {
            'train': (0, train_end),
            'val': (train_end, val_end),
            'test': (val_end, num_samples)
        }
        print(f"Random split sizes - Train: {train_end}, Val: {val_end - train_end}, Test: {num_samples - val_end}", flush=True)
        return splits
    
    def get_split_size(self, split_indices: Tuple[int, int]) -> int:
        """Get the size of a data split"""
        return split_indices[1] - split_indices[0]
    
    def get_mini_batch_iterator(self, split_indices: Tuple[int, int], batch_size: int):
        """Create an iterator that yields mini-batches of data using efficient chunking"""
        start_idx, end_idx = split_indices
        actual_batch_size = batch_size or self.batch_size
        
        # For edge classification, use much larger batches to avoid overhead
        if self.classification_type == 'edge':
            actual_batch_size = max(actual_batch_size, 1000)  # Minimum 1000 for edge
        
        # Calculate number of batches
        total_samples = end_idx - start_idx
        num_batches = (total_samples + actual_batch_size - 1) // actual_batch_size
        
        print(f"Creating iterator for {total_samples:,} samples in {num_batches:,} batches of size {actual_batch_size}", flush=True)
        
        # Use pandas chunksize for efficient reading
        try:
            chunk_reader = pd.read_csv(self.data_path, chunksize=actual_batch_size, skiprows=range(1, start_idx + 1))
            
            for batch_idx, chunk in enumerate(chunk_reader):
                if batch_idx >= num_batches:
                    break
                    
                batch_start_time = time.time()
                
                # Trim to exact range if needed
                samples_read = len(chunk)
                current_end = start_idx + (batch_idx + 1) * actual_batch_size
                if current_end > end_idx:
                    excess = current_end - end_idx
                    chunk = chunk.iloc[:-excess]
                
                load_time = time.time() - batch_start_time
                if batch_idx % max(1, num_batches // 20) == 0:  # Log every 5%
                    print(f"Batch {batch_idx + 1}/{num_batches} loaded in {load_time:.2f}s with {len(chunk)} samples", flush=True)
                
                yield chunk, batch_idx, num_batches
                
        except Exception as e:
            print(f"Chunked reading failed: {e}. Falling back to old method.", flush=True)
            # Fallback to original method
            for batch_idx in range(num_batches):
                batch_start_idx = start_idx + batch_idx * actual_batch_size
                batch_end_idx = min(start_idx + (batch_idx + 1) * actual_batch_size, end_idx)
                
                batch_data = self._load_batch_data(batch_start_idx, batch_end_idx)
                
                if len(batch_data) > 0:
                    yield batch_data, batch_idx, num_batches
    
    def _load_batch_data(self, start_idx: int, end_idx: int) -> pd.DataFrame:
        """Load a specific batch of data efficiently with skiprows optimization"""
        target_size = end_idx - start_idx
        
        try:
            # Use skiprows + nrows for maximum efficiency (much faster than chunking)
            if start_idx == 0:
                # Read from beginning
                df = pd.read_csv(self.data_path, nrows=target_size)
            else:
                # Skip rows before our target range (skip header=0, then skip start_idx data rows)
                skip_rows = list(range(1, start_idx + 1))
                df = pd.read_csv(self.data_path, skiprows=skip_rows, nrows=target_size)
            
            print(f"Loaded {len(df)} rows from range {start_idx}:{end_idx}", flush=True)
            return df
            
        except Exception as e:
            print(f"Error loading batch data {start_idx}:{end_idx}: {e}", flush=True)
            return pd.DataFrame()
    
    def load_split_data(self, split_indices: Tuple[int, int]) -> pd.DataFrame:
        """Load specific split of data - DEPRECATED: Use get_mini_batch_iterator instead"""
        # Only show warning for large datasets to reduce noise
        split_size = split_indices[1] - split_indices[0]
        if split_size > 50000:
            print("load_split_data is deprecated for large datasets. Use get_mini_batch_iterator for memory efficiency.", flush=True)
        
        start_idx, end_idx = split_indices
        
        # For backward compatibility, but limit size to prevent OOM
        max_samples = 100000  # Limit to 100k samples max
        if end_idx - start_idx > max_samples:
            print(f"Large split detected ({end_idx - start_idx} samples). Limiting to {max_samples} samples.", flush=True)
            end_idx = start_idx + max_samples
        
        return self._load_batch_data(start_idx, end_idx)


class GraphDataProcessor:
    """Process tabular data into graph format with memory-efficient batching"""
    
    def __init__(self, classification_type: str = 'edge', latent_dim: int = 16):
        self.classification_type = classification_type
        self.latent_dim = latent_dim
        self.scaler = StandardScaler()
        self.fitted = False
        
    def fit_scaler(self, data: pd.DataFrame):
        """Fit scaler on training data"""
        if not self.fitted:
            numeric_cols = [col for col in data.columns if 'latent_' in col or col in ['Amount_Paid']]
            self.scaler.fit(data[numeric_cols])
            self.fitted = True
            print("Fitted scaler on training data", flush=True)
    
    def process_mini_batch(self, data: pd.DataFrame, max_nodes: int = 5000) -> List[Data]:
        """Convert DataFrame mini-batch to PyTorch Geometric Data objects with very strict node limit"""
        if len(data) == 0:
            return []
        
        # Scale numeric features
        numeric_cols = [col for col in data.columns if 'latent_' in col or col in ['Amount_Paid']]
        data_scaled = data.copy()
        data_scaled[numeric_cols] = self.scaler.transform(data[numeric_cols])
        
        if self.classification_type == 'edge':
            return self._process_edge_mini_batch(data_scaled, max_nodes)
        else:
            return self._process_node_mini_batch(data_scaled, max_nodes)
    
    def _process_edge_mini_batch(self, data: pd.DataFrame, max_nodes: int) -> List[Data]:
        """Process edge classification mini-batch with node limit - optimized for speed"""
        graphs = []
        
        # For edge classification, be more aggressive with chunk sizes to reduce overhead
        # But still respect memory constraints
        if len(data) > max_nodes:
            # Use larger chunks but limit total chunks to prevent CUDA OOM
            chunk_size = min(max_nodes // 2, 2000)  # Larger chunks, fewer graphs
            num_chunks = (len(data) + chunk_size - 1) // chunk_size
            
            # Process only first 3 chunks to prevent memory issues
            for i in range(min(num_chunks, 3)):  
                start_idx = i * chunk_size
                end_idx = min((i + 1) * chunk_size, len(data))
                chunk_data = data.iloc[start_idx:end_idx]
                
                graph = self._create_single_edge_graph(chunk_data)
                if graph is not None:
                    graphs.append(graph)
        else:
            graph = self._create_single_edge_graph(data)
            if graph is not None:
                graphs.append(graph)
        
        return graphs
    
    def _create_single_edge_graph(self, data: pd.DataFrame) -> Optional[Data]:
        """Create a single graph from edge data"""
        if len(data) == 0:
            return None
            
        # Get unique nodes and create mapping
        all_nodes = pd.concat([data['from_node'], data['to_node']]).unique()
        node_mapping = {node: idx for idx, node in enumerate(all_nodes)}
        
        # Create node features
        num_nodes = len(all_nodes)
        node_features = torch.zeros(num_nodes, self.latent_dim, dtype=torch.float)
        
        # Aggregate edge features to create node features
        for i, node in enumerate(all_nodes):
            node_edges = data[(data['from_node'] == node) | (data['to_node'] == node)]
            if len(node_edges) > 0:
                latent_cols = [f'latent_{j}' for j in range(self.latent_dim)]
                node_features[i] = torch.tensor(node_edges[latent_cols].mean().values, dtype=torch.float)
        
        # Create edge index
        edge_index = torch.tensor([
            [node_mapping[from_node] for from_node in data['from_node']],
            [node_mapping[to_node] for to_node in data['to_node']]
        ], dtype=torch.long)
        
        # Create edge attributes
        edge_attr_cols = ['Amount_Paid', 'edge_type'] + [f'latent_{i}' for i in range(self.latent_dim)]
        edge_attr = torch.tensor(data[edge_attr_cols].values, dtype=torch.float)
        
        # Edge labels
        edge_labels = torch.tensor(data['Is_Laundering'].values, dtype=torch.long)
        
        # Create graph
        graph_data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=edge_labels
        )
        
        return graph_data
    
    def _process_node_mini_batch(self, data: pd.DataFrame, max_nodes: int) -> List[Data]:
        """Process node classification mini-batch with node limit"""
        graphs = []
        
        # If data is too large, split into much smaller sub-batches
        if len(data) > max_nodes:
            chunk_size = min(max_nodes // 5, 1000)  # Very conservative
            num_chunks = (len(data) + chunk_size - 1) // chunk_size
            
            for i in range(min(num_chunks, 5)):  # Limit chunks processed
                start_idx = i * chunk_size
                end_idx = min((i + 1) * chunk_size, len(data))
                chunk_data = data.iloc[start_idx:end_idx]
                
                graph = self._create_single_node_graph(chunk_data)
                if graph is not None:
                    graphs.append(graph)
        else:
            graph = self._create_single_node_graph(data)
            if graph is not None:
                graphs.append(graph)
        
        return graphs
    
    def _create_single_node_graph(self, data: pd.DataFrame) -> Optional[Data]:
        """Create a single graph from node data (each row is a node)"""
        if len(data) == 0:
            return None

        # Each row is a node; get node features and labels
        latent_cols = [f'latent_{j}' for j in range(self.latent_dim)]
        node_features = torch.tensor(data[latent_cols].values, dtype=torch.float)
        node_labels = torch.tensor(data['Is_Laundering'].values, dtype=torch.long)

        # No edges (fully disconnected graph)
        num_nodes = node_features.size(0)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        # For node classification, don't set edge_attr - let it be None
        # edge_attr = torch.empty((0, self.latent_dim), dtype=torch.float)

        graph_data = Data(
            x=node_features,
            edge_index=edge_index,
            # edge_attr=edge_attr,  # Commented out - let PyG handle it
            y=node_labels
        )

        return graph_data
    
    def process_batch(self, data: pd.DataFrame) -> List[Data]:
        """Legacy method for backward compatibility"""
        return self.process_mini_batch(data)


class MetricsCalculator:
    """Calculate comprehensive metrics for imbalanced classification"""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                         y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Calculate comprehensive metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
        
        # Precision, Recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', zero_division=0
        )
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1_score'] = f1
        
        # Class-wise metrics
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        metrics['precision_class_0'] = precision_per_class[0] if len(precision_per_class) > 0 else 0
        metrics['precision_class_1'] = precision_per_class[1] if len(precision_per_class) > 1 else 0
        metrics['recall_class_0'] = recall_per_class[0] if len(recall_per_class) > 0 else 0
        metrics['recall_class_1'] = recall_per_class[1] if len(recall_per_class) > 1 else 0
        metrics['f1_class_0'] = f1_per_class[0] if len(f1_per_class) > 0 else 0
        metrics['f1_class_1'] = f1_per_class[1] if len(f1_per_class) > 1 else 0
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negatives'] = tn
            metrics['false_positives'] = fp
            metrics['false_negatives'] = fn
            metrics['true_positives'] = tp
            
            # Additional metrics for imbalanced data
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Probability-based metrics
        if y_prob is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
                metrics['pr_auc'] = average_precision_score(y_true, y_prob)
            except ValueError:
                metrics['roc_auc'] = 0.0
                metrics['pr_auc'] = 0.0
        
        return metrics


class GNNTrainer:
    """Main training class for GNN models"""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Clear any existing CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # Check available GPU memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            gpu_allocated = torch.cuda.memory_allocated(0)
            gpu_cached = torch.cuda.memory_reserved(0)
            gpu_free = gpu_memory - gpu_allocated - gpu_cached
            
            print(f"GPU Memory - Total: {gpu_memory/(1024**3):.2f}GB, "
                        f"Allocated: {gpu_allocated/(1024**3):.2f}GB, "
                        f"Cached: {gpu_cached/(1024**3):.2f}GB, "
                        f"Free: {gpu_free/(1024**3):.2f}GB", flush=True)
                        
            if gpu_free < 1 * (1024**3):  # Less than 1GB free
                print("Very low GPU memory available! Consider reducing batch sizes or model complexity.", flush=True)
        
        # Data paths
        self.data_path = self._get_data_path()
        self.model_save_path = self._get_model_save_path()
        
        # Results directory for saving plots and metrics
        self.results_dir = self._get_results_dir()
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Initialize components
        self.data_loader = MemoryEfficientDataLoader(
            self.data_path, 
            batch_size=self._get_batch_size(),
            classification_type=args.classification_type
        )
        
        self.processor = GraphDataProcessor(
            classification_type=args.classification_type,
            latent_dim=args.latent_dim
        )
        
        self.metrics_calc = MetricsCalculator()
        
        # Model and training components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.early_stopping = None
        self.class_weights = None
        
    
    def _get_data_path(self) -> str:
        """Get path to the appropriate dataset"""
        base_path = f"Datasets/Processed/IBM/Small/{self.args.classification_type.title()}"
        filename = f"{self.args.autoencoder_type}_{self.args.latent_dim}d.csv"
        return os.path.join(base_path, filename)
    
    def _get_batch_size(self) -> int:
        """Get appropriate batch size with reasonable defaults"""
        if self.args.classification_type == 'edge':
            # For edge classification, use much larger batches to reduce I/O overhead
            return max(getattr(self.args, 'edge_batch_size', 2000), 1000)
        else:
            return getattr(self.args, 'node_batch_size', 512)
    
    def _get_model_save_path(self) -> str:
        """Generate model save path with hyperparameters"""
        # Create model name with all hyperparameters
        model_name_parts = [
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
        
        model_name = "_".join(model_name_parts) + ".pth"
        
        # Create save directory
        save_dir = f"Models/IBM/Small/{self.args.classification_type}"
        os.makedirs(save_dir, exist_ok=True)
        
        return os.path.join(save_dir, model_name)
    
    def _get_results_dir(self) -> str:
        """Generate results directory path for plots and metrics"""
        model_name = os.path.splitext(os.path.basename(self.model_save_path))[0]
        results_dir = os.path.join("result_outputs", model_name)
        return results_dir
    
    def create_model(self):
        """Create and initialize model"""
        # Determine input dimensions
        if self.args.classification_type == 'edge':
            edge_dim = 2 + self.args.latent_dim  # Amount_Paid + edge_type + latent features
        else:
            edge_dim = 2 + self.args.latent_dim
        
        # Base model parameters that all models accept
        model_params = {
            'num_features': self.args.latent_dim,
            'n_classes': 2,
            'n_hidden': self.args.hidden_dim,
            'num_gnn_layers': 3,
            'dropout': 0.2,
            'final_dropout': 0.5
        }
        
        # Add edge_dim only for models that need it and only for the right classification type
        if self.args.classification_type == 'edge':
            model_params['edge_dim'] = edge_dim
        elif self.args.model_type.upper() in ['RGCN', 'GINE']:
            # RGCN and GINE node classifiers still need edge_dim parameter
            model_params['edge_dim'] = edge_dim
        
        # Add architecture-specific parameters based on actual constructor signatures
        if self.args.model_type.upper() == 'GAT':
            model_params['n_heads'] = getattr(self.args, 'gat_heads', 4)
            # GAT models don't have edge_updates parameter - removed
        elif self.args.model_type.upper() == 'RGCN':
            model_params.update({
                'num_relations': getattr(self.args, 'rgcn_num_relations', 8),
                'n_bases': getattr(self.args, 'rgcn_num_bases', 4),
                # Fixed: RGCN uses 'n_bases' not 'edge_update' - removed edge_update
            })
        elif self.args.model_type.upper() == 'GINE':
            # For node classification, GINE doesn't need edge features
            if self.args.classification_type == 'node':
                model_params['edge_dim'] = 0  # No edge features for node classification
        elif self.args.model_type.upper() == 'PNA':
            # PNA requires degree information for aggregation
            # For node classification with disconnected nodes, create degree tensor with 1s
            # (minimum required to avoid division by zero)
            max_degree = 10  # Set a reasonable maximum degree
            deg = torch.ones(max_degree + 1, dtype=torch.long)  # All degrees from 0 to max_degree have count 1
            model_params['deg'] = deg
        
        self.model = create_model(
            self.args.model_type, 
            self.args.classification_type,
            **model_params
        ).to(self.device)
        
        print(f"Created {self.args.model_type} model with {sum(p.numel() for p in self.model.parameters())} parameters", flush=True)
    
    def setup_training_components(self, train_labels: np.ndarray):
        """Setup optimizer, scheduler, and class weights"""
        # Calculate class weights for imbalanced data
        classes = np.unique(train_labels)
        class_weights = compute_class_weight('balanced', classes=classes, y=train_labels)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float).to(self.device)
        
        print(f"Class weights: {self.class_weights}", flush=True)
        
        # Optimizer
        self.optimizer = Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=1e-5)
        
        # Scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(patience=10, min_delta=0.001)
    
    def save_training_plots(self, training_history: Dict, epoch: int):
        """Save training plots and metrics"""
        plt.style.use('seaborn-v0_8')
        
        # Extract metrics
        epochs = range(1, len(training_history['train']) + 1)
        train_losses = [m['loss'] for m in training_history['train']]
        val_losses = [m['loss'] for m in training_history['val']]
        train_f1 = [m['f1_score'] for m in training_history['train']]
        val_f1 = [m['f1_score'] for m in training_history['val']]
        train_acc = [m['accuracy'] for m in training_history['train']]
        val_acc = [m['accuracy'] for m in training_history['val']]
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Loss plot
        ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_title(f'Training and Validation Loss - Epoch {epoch}', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # F1 Score plot
        ax2.plot(epochs, train_f1, 'b-', label='Training F1', linewidth=2)
        ax2.plot(epochs, val_f1, 'r-', label='Validation F1', linewidth=2)
        ax2.set_title(f'Training and Validation F1 Score - Epoch {epoch}', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('F1 Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax3.plot(epochs, train_acc, 'b-', label='Training Accuracy', linewidth=2)
        ax3.plot(epochs, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
        ax3.set_title(f'Training and Validation Accuracy - Epoch {epoch}', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # ROC AUC plot (if available)
        train_auc = [m.get('roc_auc', 0) for m in training_history['train']]
        val_auc = [m.get('roc_auc', 0) for m in training_history['val']]
        if any(train_auc) or any(val_auc):
            ax4.plot(epochs, train_auc, 'b-', label='Training ROC-AUC', linewidth=2)
            ax4.plot(epochs, val_auc, 'r-', label='Validation ROC-AUC', linewidth=2)
            ax4.set_title(f'Training and Validation ROC-AUC - Epoch {epoch}', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('ROC-AUC')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'ROC-AUC not available', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('ROC-AUC Plot', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.results_dir, f'training_curves_epoch_{epoch}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training plots saved to: {plot_path}", flush=True)
    
    def save_metrics_summary(self, training_history: Dict, final_test_metrics: Dict):
        """Save detailed metrics summary to JSON and CSV"""
        
        # Create comprehensive metrics dictionary
        metrics_summary = {
            'model_info': {
                'model_type': self.args.model_type,
                'classification_type': self.args.classification_type,
                'autoencoder_type': self.args.autoencoder_type,
                'latent_dim': self.args.latent_dim,
                'epochs_completed': len(training_history['train']),
                'total_epochs': self.args.epochs,
                'learning_rate': self.args.learning_rate,
                'hidden_dim': self.args.hidden_dim,
                'batch_size': self._get_batch_size()
            },
            'training_history': training_history,
            'final_test_metrics': final_test_metrics,
            'best_validation_metrics': {
                'epoch': np.argmax([m['f1_score'] for m in training_history['val']]) + 1,
                'best_val_f1': max([m['f1_score'] for m in training_history['val']]),
                'best_val_accuracy': training_history['val'][np.argmax([m['f1_score'] for m in training_history['val']])]['accuracy'],
                'best_val_loss': training_history['val'][np.argmax([m['f1_score'] for m in training_history['val']])]['loss']
            }
        }
        
        # Save JSON summary
        json_path = os.path.join(self.results_dir, 'metrics_summary.json')
        with open(json_path, 'w') as f:
            json.dump(metrics_summary, f, indent=4, default=str)
        
        # Create CSV for easy analysis
        epochs_data = []
        for epoch, (train_metrics, val_metrics) in enumerate(zip(training_history['train'], training_history['val']), 1):
            epoch_row = {'epoch': epoch}
            # Add train metrics with prefix
            for key, value in train_metrics.items():
                epoch_row[f'train_{key}'] = value
            # Add val metrics with prefix
            for key, value in val_metrics.items():
                epoch_row[f'val_{key}'] = value
            epochs_data.append(epoch_row)
        
        csv_path = os.path.join(self.results_dir, 'training_metrics.csv')
        pd.DataFrame(epochs_data).to_csv(csv_path, index=False)
        
        # Save final test metrics separately
        test_csv_path = os.path.join(self.results_dir, 'test_metrics.csv')
        pd.DataFrame([final_test_metrics]).to_csv(test_csv_path, index=False)
        
        print(f"Metrics summary saved to: {json_path}", flush=True)
        print(f"Training metrics CSV saved to: {csv_path}", flush=True)
        print(f"Test metrics CSV saved to: {test_csv_path}", flush=True)
    
    def create_final_summary_plot(self, training_history: Dict, test_metrics: Dict):
        """Create a comprehensive final summary plot"""
        fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(20, 12))
        
        epochs = range(1, len(training_history['train']) + 1)
        
        # 1. Loss curves
        train_losses = [m['loss'] for m in training_history['train']]
        val_losses = [m['loss'] for m in training_history['val']]
        ax1.plot(epochs, train_losses, 'b-', label='Training', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='Validation', linewidth=2)
        ax1.set_title('Loss Curves', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. F1 Score curves
        train_f1 = [m['f1_score'] for m in training_history['train']]
        val_f1 = [m['f1_score'] for m in training_history['val']]
        ax2.plot(epochs, train_f1, 'b-', label='Training', linewidth=2)
        ax2.plot(epochs, val_f1, 'r-', label='Validation', linewidth=2)
        ax2.set_title('F1 Score Curves', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('F1 Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Accuracy curves
        train_acc = [m['accuracy'] for m in training_history['train']]
        val_acc = [m['accuracy'] for m in training_history['val']]
        ax3.plot(epochs, train_acc, 'b-', label='Training', linewidth=2)
        ax3.plot(epochs, val_acc, 'r-', label='Validation', linewidth=2)
        ax3.set_title('Accuracy Curves', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Precision/Recall curves
        train_prec = [m['precision'] for m in training_history['train']]
        val_prec = [m['precision'] for m in training_history['val']]
        train_rec = [m['recall'] for m in training_history['train']]
        val_rec = [m['recall'] for m in training_history['val']]
        ax4.plot(epochs, train_prec, 'b-', label='Train Precision', linewidth=2)
        ax4.plot(epochs, val_prec, 'r-', label='Val Precision', linewidth=2)
        ax4.plot(epochs, train_rec, 'b--', label='Train Recall', linewidth=2)
        ax4.plot(epochs, val_rec, 'r--', label='Val Recall', linewidth=2)
        ax4.set_title('Precision/Recall Curves', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Score')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Test metrics bar plot
        test_metrics_clean = {k: v for k, v in test_metrics.items() if isinstance(v, (int, float))}
        metrics_names = list(test_metrics_clean.keys())
        metrics_values = list(test_metrics_clean.values())
        bars = ax5.bar(range(len(metrics_names)), metrics_values, color='skyblue', alpha=0.7)
        ax5.set_title('Final Test Metrics', fontsize=14, fontweight='bold')
        ax5.set_xlabel('Metrics')
        ax5.set_ylabel('Score')
        ax5.set_xticks(range(len(metrics_names)))
        ax5.set_xticklabels(metrics_names, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{value:.3f}', 
                    ha='center', va='bottom', fontsize=10)
        
        # 6. Model configuration text
        config_text = f"""Model Configuration:
Type: {self.args.model_type}
Classification: {self.args.classification_type}
Autoencoder: {self.args.autoencoder_type}
Latent Dim: {self.args.latent_dim}
Hidden Dim: {self.args.hidden_dim}
Learning Rate: {self.args.learning_rate}
Batch Size: {self._get_batch_size()}
Epochs: {len(training_history['train'])}/{self.args.epochs}

Best Validation F1: {max(val_f1):.4f}
Final Test F1: {test_metrics.get('f1_score', 0):.4f}
Final Test Accuracy: {test_metrics.get('accuracy', 0):.4f}"""
        
        ax6.text(0.05, 0.95, config_text, transform=ax6.transAxes, fontsize=12,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        ax6.set_title('Model Summary', fontsize=14, fontweight='bold')
        ax6.axis('off')
        
        plt.tight_layout()
        
        # Save final plot
        final_plot_path = os.path.join(self.results_dir, 'final_training_summary.png')
        plt.savefig(final_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Final summary plot saved to: {final_plot_path}", flush=True)
    
    def _get_batch_size(self) -> int:
        """Get appropriate batch size based on available memory"""
        if hasattr(self.args, 'edge_batch_size'):
            return self.args.edge_batch_size
        elif hasattr(self.args, 'node_batch_size'):
            return self.args.node_batch_size
        else:
            return 1000  # Default fallback
    
    def train_epoch_mini_batch(self, split_indices: Tuple[int, int]) -> Dict[str, float]:
        """Train for one epoch using mini-batching"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        num_batches_processed = 0
        
        # Use reasonable batch size - larger for edges to reduce overhead
        if self.args.classification_type == 'edge':
            mini_batch_size = max(self._get_batch_size(), 1000)  # Minimum 1000 for edge
        else:
            mini_batch_size = min(self._get_batch_size() // 10, 500)  # Smaller for node
        
        # Process graphs one at a time to minimize memory usage
        max_graphs_in_memory = 1  # Process only one graph at a time
        
        batch_count = 0
        for batch_data, batch_idx, total_batches in self.data_loader.get_mini_batch_iterator(
            split_indices, mini_batch_size
        ):
            # Debug logging to track progress
            if batch_idx == 0:
                print(f"Processing first training mini-batch with {len(batch_data)} samples", flush=True)
            
            # Process this mini-batch into graphs
            start_time = time.time()
            graphs = self.processor.process_mini_batch(batch_data)
            process_time = time.time() - start_time
            
            if batch_idx == 0:
                print(f"Graph processing took {process_time:.2f}s, created {len(graphs)} graphs", flush=True)
            
            # Remove debug mode limitation - let it process all batches for real training
            batch_count += 1
            # Removed debug break to allow full training
            
            # Process graphs one at a time to minimize memory usage
            graphs_processed = 0
            for graph_data in graphs[:max_graphs_in_memory]:  # Limit graphs in memory
                if graph_data is None:
                    continue

                # Ensure we have a small graph
                if graph_data.x.size(0) > 10000:  # Skip very large graphs
                    print(f"Skipping large graph with {graph_data.x.size(0)} nodes", flush=True)
                    continue

                graph_data = graph_data.to(self.device)

                output = None
                loss = None
                try:
                    self.optimizer.zero_grad()

                    # Forward pass
                    if self.args.classification_type == 'edge':
                        output = self.model(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
                        labels = graph_data.y
                    else:
                        # For node classification, if edge_attr is empty or None, pass None
                        edge_attr = None
                        if hasattr(graph_data, 'edge_attr') and graph_data.edge_attr is not None and graph_data.edge_attr.size(0) > 0:
                            edge_attr = graph_data.edge_attr
                        output = self.model(graph_data.x, graph_data.edge_index, edge_attr)
                        labels = graph_data.y

                    # Calculate loss with class weights
                    criterion = nn.CrossEntropyLoss(weight=self.class_weights)
                    loss = criterion(output, labels)

                    # Backward pass
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                    total_loss += loss.item()
                    num_batches_processed += 1

                    # Collect predictions
                    probs = F.softmax(output, dim=1)[:, 1]
                    preds = output.argmax(dim=1)

                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.detach().cpu().numpy())

                    graphs_processed += 1

                except torch.cuda.OutOfMemoryError:
                    print(f"OOM error on graph with {graph_data.x.size(0)} nodes, skipping...", flush=True)
                    torch.cuda.empty_cache()
                    continue
                finally:
                    # Clear cache aggressively after each graph
                    del graph_data
                    if output is not None:
                        del output
                    if loss is not None:
                        del loss
                    torch.cuda.empty_cache()
            
            # Progress logging - more frequent for debugging
            if batch_idx % max(1, total_batches // 10) == 0 or batch_idx < 5:
                print(f"Training batch {batch_idx + 1}/{total_batches}, processed {graphs_processed} graphs, samples processed: {batch_count * mini_batch_size}", flush=True)
        
        # Calculate metrics
        if len(all_labels) > 0:
            metrics = self.metrics_calc.calculate_metrics(
                np.array(all_labels), 
                np.array(all_preds), 
                np.array(all_probs)
            )
            metrics['loss'] = total_loss / max(num_batches_processed, 1)
        else:
            metrics = {'loss': 0, 'accuracy': 0, 'f1_score': 0}
        
        return metrics
    
    def evaluate_mini_batch(self, split_indices: Tuple[int, int]) -> Dict[str, float]:
        """Evaluate model using mini-batching"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        num_batches_processed = 0
        
        # Mini-batch size for evaluation - use reasonable sizes
        if self.args.classification_type == 'edge':
            mini_batch_size = max(self._get_batch_size(), 1000)  # Minimum 1000 for edge
        else:
            mini_batch_size = min(self._get_batch_size() // 5, 1000)  # Reasonable size for node
        
        # Process graphs one at a time
        max_graphs_in_memory = 1
        
        with torch.no_grad():
            for batch_data, batch_idx, total_batches in self.data_loader.get_mini_batch_iterator(
                split_indices, mini_batch_size
            ):
                # Process this mini-batch into graphs
                graphs = self.processor.process_mini_batch(batch_data)
                
                # Process graphs one at a time to minimize memory usage
                graphs_processed = 0
                for graph_data in graphs[:max_graphs_in_memory]:
                    if graph_data is None:
                        continue

                    # Skip very large graphs
                    if graph_data.x.size(0) > 10000:
                        print(f"Skipping large graph with {graph_data.x.size(0)} nodes", flush=True)
                        continue

                    graph_data = graph_data.to(self.device)

                    output = None
                    loss = None
                    try:
                        # Forward pass
                        if self.args.classification_type == 'edge':
                            output = self.model(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
                            labels = graph_data.y
                        else:
                            # For node classification, if edge_attr is empty or None, pass None
                            edge_attr = None
                            if hasattr(graph_data, 'edge_attr') and graph_data.edge_attr is not None and graph_data.edge_attr.size(0) > 0:
                                edge_attr = graph_data.edge_attr
                            output = self.model(graph_data.x, graph_data.edge_index, edge_attr)
                            labels = graph_data.y

                        # Calculate loss
                        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
                        loss = criterion(output, labels)
                        total_loss += loss.item()
                        num_batches_processed += 1

                        # Collect predictions
                        probs = F.softmax(output, dim=1)[:, 1]
                        preds = output.argmax(dim=1)

                        all_preds.extend(preds.cpu().numpy())
                        all_labels.extend(labels.cpu().numpy())
                        all_probs.extend(probs.cpu().numpy())

                        graphs_processed += 1

                    except torch.cuda.OutOfMemoryError:
                        print(f"OOM error during evaluation on graph with {graph_data.x.size(0)} nodes, skipping...", flush=True)
                        torch.cuda.empty_cache()
                        continue
                    finally:
                        # Clear cache aggressively
                        del graph_data
                        if output is not None:
                            del output
                        if loss is not None:
                            del loss
                        torch.cuda.empty_cache()
                
                # Progress logging for validation
                if batch_idx % max(1, total_batches // 10) == 0:
                    print(f"Evaluation batch {batch_idx + 1}/{total_batches}, processed {graphs_processed} graphs", flush=True)
        
        # Calculate metrics
        if len(all_labels) > 0:
            metrics = self.metrics_calc.calculate_metrics(
                np.array(all_labels), 
                np.array(all_preds), 
                np.array(all_probs)
            )
            metrics['loss'] = total_loss / max(num_batches_processed, 1)
        else:
            metrics = {'loss': 0, 'accuracy': 0, 'f1_score': 0}
        
        return metrics
    
    def train(self):
        """Main training loop with mini-batching"""
        print("Starting training process...", flush=True)
        
        # Create temporal splits
        splits = self.data_loader.create_temporal_splits()
        self.train_indices = splits['train']
        self.val_indices = splits['val']
        self.test_indices = splits['test']
        
        # Get dataset sizes
        train_size = self.data_loader.get_split_size(self.train_indices)
        val_size = self.data_loader.get_split_size(self.val_indices)
        test_size = self.data_loader.get_split_size(self.test_indices)
        
        print(f"Dataset sizes - Train: {train_size:,}, Val: {val_size:,}, Test: {test_size:,}", flush=True)
        
        # Load small sample to fit scaler and get class distribution using mini-batch iterator
        sample_size = min(10000, self.data_loader.get_split_size(splits['train']) // 10)
        sample_indices = (splits['train'][0], splits['train'][0] + sample_size)
        
        # Get first mini-batch for scaler fitting
        for sample_data, _, _ in self.data_loader.get_mini_batch_iterator(sample_indices, sample_size):
            self.processor.fit_scaler(sample_data)
            # Get class distribution for balanced training
            train_labels = sample_data['Is_Laundering'].values
            break  # Only need first batch
        print(f"Sample class distribution: "
                    f"Class 0: {np.sum(train_labels == 0)}, "
                    f"Class 1: {np.sum(train_labels == 1)}", flush=True)
        
        # Create model and setup training
        self.create_model()
        self.setup_training_components(train_labels)
        
        # Training loop with mini-batching
        best_val_f1 = 0
        training_history = {'train': [], 'val': []}
        
        for epoch in range(self.args.epochs):
            print(f"\nEpoch {epoch + 1}/{self.args.epochs}", flush=True)
            
            # Training with mini-batching
            train_metrics = self.train_epoch_mini_batch(self.train_indices)
            training_history['train'].append(train_metrics)
            
            # Validation with mini-batching
            val_metrics = self.evaluate_mini_batch(self.val_indices)
            training_history['val'].append(val_metrics)
            
            # Detailed metrics output
            print(f"EPOCH {epoch + 1} RESULTS:", flush=True)
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1_score']:.4f}, "
                        f"Acc: {train_metrics['accuracy']:.4f}, Prec: {train_metrics['precision']:.4f}, "
                        f"Rec: {train_metrics['recall']:.4f}, ROC-AUC: {train_metrics.get('roc_auc', 0):.4f}", flush=True)
            
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, F1: {val_metrics['f1_score']:.4f}, "
                        f"Acc: {val_metrics['accuracy']:.4f}, Prec: {val_metrics['precision']:.4f}, "
                        f"Rec: {val_metrics['recall']:.4f}, ROC-AUC: {val_metrics.get('roc_auc', 0):.4f}", flush=True)
            
            # Save training plots every 5 epochs or at the end
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.args.epochs:
                self.save_training_plots(training_history, epoch + 1)
            
            # Learning rate scheduling
            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step(val_metrics['f1_score'])
            new_lr = self.optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                print(f"  Learning rate reduced from {current_lr:.6f} to {new_lr:.6f}", flush=True)
            
            # Early stopping
            if self.early_stopping(val_metrics['f1_score'], self.model):
                print(f"Early stopping at epoch {epoch + 1}", flush=True)
                break
            
            # Save best model
            if val_metrics['f1_score'] > best_val_f1:
                best_val_f1 = val_metrics['f1_score']
                torch.save(self.model.state_dict(), self.model_save_path)
                print(f"Saved best model with F1: {best_val_f1:.4f}", flush=True)
        
        # Final evaluation on test set with mini-batching
        print("\nEvaluating on test set...", flush=True)
        
        # Load best model
        self.model.load_state_dict(torch.load(self.model_save_path))
        test_metrics = self.evaluate_mini_batch(self.test_indices)
        
        # Add final test metrics to training history for comprehensive plotting
        training_history['test'] = [{
            'loss': test_metrics['loss'],
            'accuracy': test_metrics['accuracy'],
            'f1_score': test_metrics['f1_score'],
            'precision': test_metrics['precision'],
            'recall': test_metrics['recall'],
            'roc_auc': test_metrics.get('roc_auc', 0)
        }]
        
        # Save final training plots and comprehensive metrics
        self.save_training_plots(training_history, self.args.epochs)
        self.create_final_summary_plot(training_history, test_metrics)
        self.save_metrics_summary(training_history, test_metrics)
        
        # Log final results
        print("\n" + "="*50, flush=True)
        print("FINAL TEST RESULTS", flush=True)
        print("="*50, flush=True)
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}", flush=True)
        
        results_dir = self._get_results_dir()
        print(f"\nModel saved to: {self.model_save_path}", flush=True)
        print(f"Training plots and metrics saved to: {results_dir}", flush=True)
        
        return test_metrics


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='GNN Training for Money Laundering Detection')
    
    # Required arguments
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['GAT', 'RGCN', 'GINE', 'PNA'],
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
    
    # Data splitting
    parser.add_argument('--cv_folds', type=int, required=True,
                       help='Number of CV folds (not used, kept for compatibility)')
    parser.add_argument('--data_split_strategy', type=str, required=True,
                       help='Data splitting strategy')
    
    # Batch sizes
    parser.add_argument('--edge_batch_size', type=int, default=1024,
                       help='Batch size for edge classification')
    parser.add_argument('--node_batch_size', type=int, default=512,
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
    
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_arguments()
    
    # Convert string boolean arguments
    for attr in ['gat_edge_updates', 'rgcn_edge_updates', 'gine_edge_updates', 'pna_edge_updates']:
        if hasattr(args, attr):
            setattr(args, attr, getattr(args, attr) == 'True')
    
    try:
        # Initialize trainer
        trainer = GNNTrainer(args)
        
        # Start training
        test_metrics = trainer.train()
        
        print("Training completed successfully!", flush=True)
        
    except Exception as e:
        print(f"Training failed with error: {str(e)}", flush=True)
        raise e
    finally:
        # Clean up
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()
