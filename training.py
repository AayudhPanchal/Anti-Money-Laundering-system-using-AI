#!/usr/bin/env python3
"""
GNN Training Script for Anti-Money Laundering Detection

This script provides training for Graph Neural Networks (GNNs) on anti-money laundering datasets.
Supports GAT, GINE, RGCN, PNA architectures for edge-level classification.
"""

print("=== PYTHON SCRIPT LOADING ===", flush=True)

import os
import sys
import warnings
import time
import argparse
import random
print("Standard library imports successful", flush=True)

import numpy as np
import pandas as pd
print("NumPy and Pandas imports successful", flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
print("PyTorch imports successful", flush=True)

from torch_geometric.data import Data
from torch_geometric.utils import degree
print("PyTorch Geometric imports successful", flush=True)

from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, classification_report, 
                           confusion_matrix)
print("Scikit-learn imports successful", flush=True)
import matplotlib.pyplot as plt
import seaborn as sns
import json
from collections import defaultdict
import pickle

# Import our GNN models
print("Importing custom models...", flush=True)
from models import create_model, get_model_info
print("Custom models imported successfully", flush=True)

# Configure warnings and plotting
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Set random seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class GNNTrainer:
    """
    GNN Trainer class for Anti-Money Laundering Detection
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config['device'])
        set_seeds(config['random_seed'])
        
        # Auto-set data split strategy based on classification type
        if self.config['data_split_strategy'] == 'auto':
            if self.config['classification_type'] == 'edge':
                self.config['data_split_strategy'] = 'stratified'  # Use stratified for better class balance
                print("Auto-selected 'stratified' split strategy for edge classification (better class balance)", flush=True)
            else:
                self.config['data_split_strategy'] = 'stratified'  # Node data lacks timestamps
                print("Auto-selected 'stratified' split strategy for node classification (no timestamps)", flush=True)
        
        print("GNN Trainer initialized!", flush=True)
        print(f"Device: {self.device}", flush=True)
        print(f"Model: {config['model_type']}", flush=True)
        print(f"Classification: {config['classification_type']}", flush=True)
        print(f"Dataset: {config['autoencoder_type']}{config['latent_dim']}d", flush=True)
        print(f"Data Split Strategy: {self.config['data_split_strategy']}", flush=True)
        
        # Check GPU memory and optimize batch sizes
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            gpu_free = gpu_memory - torch.cuda.memory_allocated(0) / (1024**3)
            print(f"GPU Memory: {gpu_free:.1f} GB free / {gpu_memory:.1f} GB total", flush=True)
            
            # Dynamic batch size adjustment for huge datasets
            if gpu_free < 6:
                self.config['edge_batch_size'] = 512
                self.config['node_batch_size'] = 256
            elif gpu_free < 12:
                self.config['edge_batch_size'] = 1024
                self.config['node_batch_size'] = 512
            else:
                self.config['edge_batch_size'] = min(self.config.get('edge_batch_size', 2048), 4096)
                self.config['node_batch_size'] = min(self.config.get('node_batch_size', 1024), 2048)
            
            print(f"Optimized batch sizes - Edges: {self.config['edge_batch_size']}, Nodes: {self.config['node_batch_size']}", flush=True)
    
    def clear_gpu_memory(self):
        """Clear GPU memory cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    def load_dataset(self):
        """
        Load ONLY the specific required dataset for training - optimized for memory efficiency
        """
        # Construct organized dataset path based on classification type
        classification_folder = self.config['classification_type'].capitalize()  # 'Node' or 'Edge'
        dataset_dir = os.path.join('./Datasets/Processed/IBM/Small', classification_folder)
        
        # Construct dataset filename (ONLY load the specific required dataset)
        dataset_name = f"{self.config['autoencoder_type']}_{self.config['latent_dim']}d.csv"
        dataset_path = os.path.join(dataset_dir, dataset_name)
        
        print(f"Loading SPECIFIC dataset: {dataset_name}", flush=True)
        print(f"Dataset path: {dataset_path}", flush=True)
        
        if not os.path.exists(dataset_path):
            print(f"Dataset directory: {dataset_dir}", flush=True)
            
            # Check if directory exists
            if not os.path.exists(dataset_dir):
                print(f"Dataset directory not found: {dataset_dir}", flush=True)
                available_dirs = []
                base_dir = './Datasets/Processed/IBM/Small'
                if os.path.exists(base_dir):
                    available_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
                raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}\nAvailable directories: {available_dirs}")
            
            # Check available files in directory
            available_files = [f for f in os.listdir(dataset_dir) if f.endswith('.csv')]
            raise FileNotFoundError(f"Dataset not found: {dataset_path}\nAvailable files in {classification_folder}/: {available_files}")
        
        # Check file size 
        file_size = os.path.getsize(dataset_path) / (1024**2)  # Size in MB
        print(f"Dataset file size: {file_size:.1f} MB", flush=True)
        
        # Store dataset path for out-of-core training
        self.dataset_path = dataset_path
        self.dataset_size_mb = file_size
        
        # Load only basic info and metadata - NOT the entire dataset
        print(f"Loading dataset metadata (first 1000 rows)...", flush=True)
        df_sample = pd.read_csv(dataset_path, nrows=1000)
        
        # Get total row count efficiently
        print("Counting total dataset rows...", flush=True)
        total_rows = sum(1 for _ in open(dataset_path)) - 1  # Subtract header
        
        print(f"ENTIRE Dataset Info:", flush=True)
        print(f"   Total Rows: {total_rows:,}", flush=True)
        print(f"   Columns: {len(df_sample.columns)}", flush=True)
        print(f"   File Size: {file_size:.1f} MB", flush=True)
        print(f"   Training on ENTIRE dataset (no sampling!)", flush=True)
        
        # Check for target column
        target_col = 'Is_Laundering'
        if target_col not in df_sample.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        
        # Get approximate target distribution from sample
        sample_target_dist = df_sample[target_col].value_counts()
        sample_pos_ratio = sample_target_dist.get(1, 0) / len(df_sample)
        
        print(f"Sample Target Distribution (from first 1000 rows):", flush=True)
        print(f"   Negative (0): {sample_target_dist.get(0, 0):,} ({(1-sample_pos_ratio)*100:.2f}%)", flush=True)
        print(f"   Positive (1): {sample_target_dist.get(1, 0):,} ({sample_pos_ratio*100:.2f}%)", flush=True)
        
        # Store metadata only (not full dataset)
        self.total_rows = total_rows
        self.df_columns = df_sample.columns.tolist()
        self.target_col = target_col
        self.pos_ratio = sample_pos_ratio  # Approximate from sample
        
        # Clear sample data to save memory
        del df_sample
        self.clear_gpu_memory()
        
        return total_rows, target_col, sample_pos_ratio
    
    def _load_dataset_chunk_generator(self, chunk_size=10000):
        """
        Generator that yields chunks of the dataset for out-of-core training on ENTIRE dataset
        """
        print(f"Creating chunk generator for ENTIRE dataset (chunk_size={chunk_size:,})", flush=True)
        
        chunk_count = 0
        for chunk in pd.read_csv(self.dataset_path, chunksize=chunk_size):
            chunk_count += 1
            if chunk_count % 10 == 0:
                print(f"   Yielding chunk {chunk_count} ({len(chunk):,} rows)...", flush=True)
            yield chunk
        
        print(f"Generated {chunk_count} chunks from ENTIRE dataset", flush=True)
    
    def _prepare_graph_data_streaming(self):
        """
        Prepare graph structure from ENTIRE dataset using streaming approach
        """
        print("Preparing graph data from ENTIRE dataset (streaming mode)...", flush=True)
        
        if self.config['classification_type'] == 'edge':
            return self._prepare_edge_data_streaming()
        else:
            return self._prepare_node_data_streaming()
    
    def _prepare_edge_data_streaming(self):
        """
        Prepare edge-level data using streaming approach for ENTIRE dataset
        """
        print("Streaming ENTIRE edge dataset for graph preparation...", flush=True)
        
        from_col = 'from_node'
        to_col = 'to_node'
        
        # First pass: collect all unique nodes and feature columns from ENTIRE dataset
        print("First pass: Collecting unique nodes and metadata from ENTIRE dataset...", flush=True)
        all_nodes = set()
        feature_cols = None
        total_edges = 0
        
        for chunk_num, chunk in enumerate(self._load_dataset_chunk_generator(chunk_size=50000)):
            if feature_cols is None:
                excluded_cols = [from_col, to_col, self.target_col, 'Timestamp']
                feature_cols = [col for col in chunk.columns if col not in excluded_cols]
                print(f"Feature columns detected: {len(feature_cols)}", flush=True)
            
            # Collect unique nodes
            chunk_nodes = set(chunk[from_col].tolist() + chunk[to_col].tolist())
            all_nodes.update(chunk_nodes)
            total_edges += len(chunk)
            
            if (chunk_num + 1) % 20 == 0:
                print(f"   Processed {(chunk_num + 1) * 50000:,} edges, found {len(all_nodes):,} unique nodes", flush=True)
        
        # Create node mapping
        print(f"Creating node mapping for {len(all_nodes):,} nodes...", flush=True)
        all_nodes = list(all_nodes)
        node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
        
        print(f"Graph Statistics (ENTIRE dataset):", flush=True)
        print(f"   Total Nodes: {len(all_nodes):,}", flush=True)
        print(f"   Total Edges: {total_edges:,}", flush=True)
        print(f"   Features per edge: {len(feature_cols)}", flush=True)
        
        # Store metadata for streaming training
        self.streaming_metadata = {
            'node_to_idx': node_to_idx,
            'all_nodes': all_nodes,
            'feature_cols': feature_cols,
            'num_nodes': len(all_nodes),
            'num_edges': total_edges,
            'feature_dim': len(feature_cols)
        }
        
        return self.streaming_metadata
    
    def _prepare_node_data_streaming(self):
        """
        Prepare node-level data using streaming approach for ENTIRE dataset
        """
        print("Streaming ENTIRE node dataset for graph preparation...", flush=True)
        
        node_id_col = 'node_id'
        
        # First pass: get metadata from ENTIRE dataset
        print("First pass: Collecting node metadata from ENTIRE dataset...", flush=True)
        all_node_ids = []
        feature_cols = None
        total_nodes = 0
        
        for chunk_num, chunk in enumerate(self._load_dataset_chunk_generator(chunk_size=50000)):
            if feature_cols is None:
                excluded_cols = [node_id_col, self.target_col]
                feature_cols = [col for col in chunk.columns if col not in excluded_cols]
                print(f"Node feature columns detected: {len(feature_cols)}", flush=True)
            
            all_node_ids.extend(chunk[node_id_col].tolist())
            total_nodes += len(chunk)
            
            if (chunk_num + 1) % 20 == 0:
                print(f"   Processed {(chunk_num + 1) * 50000:,} nodes", flush=True)
        
        # Create node mapping
        node_to_idx = {node_id: idx for idx, node_id in enumerate(all_node_ids)}
        
        print(f"Graph Statistics (ENTIRE dataset):", flush=True)
        print(f"   Total Nodes: {len(all_node_ids):,}", flush=True)
        print(f"   Features per node: {len(feature_cols)}", flush=True)
        
        # Store metadata for streaming training
        self.streaming_metadata = {
            'node_to_idx': node_to_idx,
            'all_node_ids': all_node_ids,
            'feature_cols': feature_cols,
            'num_nodes': len(all_node_ids),
            'feature_dim': len(feature_cols)
        }
        
        return self.streaming_metadata
    
    def prepare_graph_data(self):
        """
        Prepare data for GNN training using streaming approach for ENTIRE dataset
        """
        print("Preparing graph data from ENTIRE dataset (streaming mode)...", flush=True)
        
        # Use streaming approach for huge datasets
        return self._prepare_graph_data_streaming()
    
    def _prepare_edge_data(self):
        """
        Prepare edge-level data for GNN training - Updated for your dataset structure
        """
        # Your dataset uses 'from_node', 'to_node' instead of 'From Bank', 'To Bank'
        from_col = 'from_node'
        to_col = 'to_node'
        
        # Identify node and edge features
        excluded_cols = [from_col, to_col, self.target_col, 'Timestamp']
        feature_cols = [col for col in self.df.columns if col not in excluded_cols]
        
        print(f"Feature columns detected: {len(feature_cols)}", flush=True)
        print(f"   Sample features: {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}", flush=True)
        
        # Create node mapping
        print("Creating node mapping...", flush=True)
        all_nodes = pd.concat([self.df[from_col], self.df[to_col]]).unique()
        node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
        
        print(f"Graph Statistics:", flush=True)
        print(f"   Nodes: {len(all_nodes):,}", flush=True)
        print(f"   Edges: {len(self.df):,}", flush=True)
        print(f"   Features per edge: {len(feature_cols)}", flush=True)
        
        # Create edge index - this might take time for large datasets
        print("Creating edge index...", flush=True)
        edge_index = torch.tensor([
            [node_to_idx[sender] for sender in self.df[from_col]],
            [node_to_idx[receiver] for receiver in self.df[to_col]]
        ], dtype=torch.long)
        
        # Edge features and targets
        print("Processing edge features...", flush=True)
        edge_attr = torch.tensor(self.df[feature_cols].values, dtype=torch.float)
        edge_labels = torch.tensor(self.df[self.target_col].values, dtype=torch.long)
        
        # Create node features from latent dimensions
        latent_cols = [col for col in feature_cols if col.startswith('latent_')]
        
        if latent_cols:
            print(f"Using {len(latent_cols)} latent features for node embeddings...", flush=True)
            # Create node features by aggregating latent features from edges
            node_features = torch.zeros(len(all_nodes), len(latent_cols))
            
            # Simple aggregation: take mean of latent features for each node
            latent_data = self.df[latent_cols].values
            for i, (from_node, to_node) in enumerate(zip(self.df[from_col], self.df[to_col])):
                from_idx = node_to_idx[from_node]
                to_idx = node_to_idx[to_node]
                
                # Add latent features to both nodes
                node_features[from_idx] += torch.tensor(latent_data[i], dtype=torch.float)
                node_features[to_idx] += torch.tensor(latent_data[i], dtype=torch.float)
                
                if i % 100000 == 0 and i > 0:
                    print(f"   Processed {i:,} edges for node features...", flush=True)
            
            # Normalize by degree
            node_degree = torch.zeros(len(all_nodes))
            for from_node, to_node in zip(self.df[from_col], self.df[to_col]):
                node_degree[node_to_idx[from_node]] += 1
                node_degree[node_to_idx[to_node]] += 1
            
            # Avoid division by zero
            node_degree = torch.clamp(node_degree, min=1)
            node_features = node_features / node_degree.unsqueeze(1)
        else:
            # Fallback: random node features
            print("No latent features found, using random node features...", flush=True)
            node_features = torch.randn(len(all_nodes), self.config['latent_dim'])
        
        print("Graph data preparation completed!", flush=True)
        
        graph_data = {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'edge_labels': edge_labels,
            'num_nodes': len(all_nodes),
            'num_edges': len(self.df),
            'feature_dim': len(feature_cols),
            'node_to_idx': node_to_idx,
            'feature_cols': feature_cols
        }
        
        self.graph_data = graph_data
        return graph_data
    
    def _prepare_node_data(self):
        """
        Prepare node-level data for GNN training
        """
        print("Preparing node-level data...", flush=True)
        
        # Node datasets have: node_id, Is_Laundering, latent_0, latent_1, ..., latent_N
        node_id_col = 'node_id'
        
        # Identify node features (all latent dimensions)
        excluded_cols = [node_id_col, self.target_col]
        feature_cols = [col for col in self.df.columns if col not in excluded_cols]
        latent_cols = [col for col in feature_cols if col.startswith('latent_')]
        
        print(f"Node feature columns detected: {len(feature_cols)}", flush=True)
        print(f"   Latent features: {len(latent_cols)}", flush=True)
        print(f"   Sample features: {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}", flush=True)
        
        # Create node mapping from node_id
        node_ids = self.df[node_id_col].values
        node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
        
        print(f"Graph Statistics:", flush=True)
        print(f"   Nodes: {len(node_ids):,}", flush=True)
        print(f"   Features per node: {len(feature_cols)}", flush=True)
        
        # Node features - use all the latent features
        print("Processing node features...", flush=True)
        node_features = torch.tensor(self.df[feature_cols].values, dtype=torch.float)
        node_labels = torch.tensor(self.df[self.target_col].values, dtype=torch.long)
        
        # For node classification, we need to create edges between nodes
        # Since we don't have explicit edge information in node datasets,
        # we'll create a graph structure based on node similarity or use a complete graph
        print("Creating edge structure for node classification...", flush=True)
        
        # Option 1: Create edges based on feature similarity (more realistic)
        # We'll connect nodes that are similar in the latent space
        if len(latent_cols) > 0:
            print("Creating edges based on latent feature similarity...", flush=True)
            latent_features = self.df[latent_cols].values
            
            # Use a subset for edge creation to avoid memory issues
            num_nodes = len(node_ids)
            max_edges_per_node = min(10, num_nodes - 1)  # Connect each node to at most 10 similar nodes
            
            edge_pairs = []
            
            # For memory efficiency, process in batches
            batch_size = min(1000, num_nodes)
            for i in range(0, num_nodes, batch_size):
                end_i = min(i + batch_size, num_nodes)
                batch_features = latent_features[i:end_i]
                
                # Compute cosine similarity or Euclidean distance
                from sklearn.metrics.pairwise import cosine_similarity
                similarities = cosine_similarity(batch_features, latent_features)
                
                # For each node in batch, connect to most similar nodes
                for j, node_idx in enumerate(range(i, end_i)):
                    # Get indices of most similar nodes (excluding self)
                    sim_scores = similarities[j]
                    sim_scores[node_idx] = -1  # Exclude self
                    
                    # Get top-k most similar nodes
                    top_k_indices = sim_scores.argsort()[-max_edges_per_node:]
                    
                    # Add edges
                    for target_idx in top_k_indices:
                        if target_idx != node_idx and sim_scores[target_idx] > 0.1:  # Similarity threshold
                            edge_pairs.append([node_idx, target_idx])
                
                # Progress update
                if (i // batch_size) % 10 == 0:
                    print(f"   Processed {end_i:,}/{num_nodes:,} nodes for edge creation", flush=True)
                    
        else:
            print("No latent features found, creating sparse random graph...", flush=True)
            # Fallback: create a sparse random graph
            import random
            edge_pairs = []
            edges_per_node = min(5, len(node_ids) - 1)
            
            for i in range(len(node_ids)):
                # Connect each node to a few random other nodes
                targets = random.sample([j for j in range(len(node_ids)) if j != i], 
                                      min(edges_per_node, len(node_ids) - 1))
                for target in targets:
                    edge_pairs.append([i, target])
        
        # Convert edge pairs to edge_index tensor
        if edge_pairs:
            edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
            print(f"   Created {len(edge_pairs):,} edges", flush=True)
        else:
            # Fallback: create a simple chain graph
            print("Creating fallback chain graph...", flush=True)
            edge_pairs = [[i, i+1] for i in range(len(node_ids)-1)]
            edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        
        # For node classification, we don't need edge attributes
        # (or we can create dummy edge attributes)
        num_edges = edge_index.size(1)
        edge_attr = torch.ones(num_edges, 1, dtype=torch.float)  # Dummy edge attributes
        
        print("Node-level graph data preparation completed!", flush=True)
        
        graph_data = {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'node_labels': node_labels,  # Different from edge_labels
            'num_nodes': len(node_ids),
            'num_edges': num_edges,
            'feature_dim': len(feature_cols),
            'node_to_idx': node_to_idx,
            'feature_cols': feature_cols,
            'node_ids': node_ids
        }
        
        self.graph_data = graph_data
        return graph_data
    
    def create_cv_splits(self):
        """
        Create cross-validation splits for ENTIRE dataset using streaming approach
        """
        print(f"Creating {self.config['cv_folds']}-fold cross-validation splits for ENTIRE dataset...", flush=True)
        
        # For streaming approach, we'll create index-based splits
        total_samples = self.total_rows
        indices = np.arange(total_samples)
        
        # Create stratified splits using approximate class distribution
        print(f"Creating splits for {total_samples:,} total samples", flush=True)
        
        if self.config['data_split_strategy'] == 'stratified':
            # For stratified splits with streaming, we need to read labels
            print("Reading labels for stratified splitting...", flush=True)
            all_labels = []
            
            for chunk in self._load_dataset_chunk_generator(chunk_size=50000):
                all_labels.extend(chunk[self.target_col].tolist())
            
            all_labels = np.array(all_labels)
            
            cv_splitter = StratifiedKFold(
                n_splits=self.config['cv_folds'], 
                shuffle=True, 
                random_state=self.config['random_seed']
            )
            splits = list(cv_splitter.split(indices, all_labels))
            
        elif self.config['data_split_strategy'] == 'temporal':
            cv_splitter = TimeSeriesSplit(n_splits=self.config['cv_folds'])
            splits = list(cv_splitter.split(indices))
            
        else:  # random
            cv_splitter = KFold(
                n_splits=self.config['cv_folds'], 
                shuffle=True, 
                random_state=self.config['random_seed']
            )
            splits = list(cv_splitter.split(indices))
        
        print(f"Created {len(splits)} CV splits using '{self.config['data_split_strategy']}' strategy", flush=True)
        
        # Analyze split balance
        for i, (train_idx, val_idx) in enumerate(splits):
            train_total = len(train_idx)
            val_total = len(val_idx)
            
            print(f"   Fold {i+1}: Train {train_total:,} | Val {val_total:,}", flush=True)
        
        self.cv_splits = splits
        return splits
    
    def create_data_loaders(self, train_idx, val_idx):
        """
        Create streaming data loaders for training and validation on ENTIRE dataset
        """
        print(f"Creating streaming data loaders (Train: {len(train_idx):,}, Val: {len(val_idx):,})", flush=True)
        
        # Store indices for streaming data loading
        self.current_train_idx = set(train_idx)
        self.current_val_idx = set(val_idx)
        
        # For streaming approach, we don't pre-load data but create metadata
        return train_idx, val_idx
    
    def create_model(self):
        """
        Create GNN model based on configuration and streaming metadata
        """
        print(f"Creating {self.config['model_type']} model for {self.config['classification_type']}-level classification...", flush=True)
        
        # Use streaming metadata for model creation
        num_features = self.streaming_metadata['feature_dim']
        # Set edge_dim to the actual number of edge features from the dataset
        edge_dim = self.streaming_metadata['feature_dim'] if self.config['classification_type'] == 'edge' else 1
        
        # Base model parameters
        model_kwargs = {
            'num_features': num_features,
            'n_classes': self.config['num_classes'],
            'n_hidden': self.config['hidden_dim'],
            'num_gnn_layers': self.config['num_gnn_layers'],
            'dropout': self.config['dropout'],
            'final_dropout': self.config['final_dropout'],
            'edge_dim': edge_dim
        }
        
        # Add model-specific parameters
        if self.config['model_type'] == 'GAT':
            model_kwargs.update({
                'n_heads': self.config['gat_heads']
            })
            if self.config['classification_type'] == 'edge':
                model_kwargs['edge_updates'] = self.config['gat_edge_updates']
                
        elif self.config['model_type'] == 'RGCN':
            model_kwargs.update({
                'num_relations': self.config['rgcn_num_relations'],
                'n_bases': self.config['rgcn_num_bases']
            })
            if self.config['classification_type'] == 'edge':
                model_kwargs['edge_update'] = self.config['rgcn_edge_updates']
                
        elif self.config['model_type'] == 'GINE':
            if self.config['classification_type'] == 'edge':
                model_kwargs['edge_updates'] = self.config['gine_edge_updates']
                
        elif self.config['model_type'] == 'PNA':
            # For PNA with streaming, use approximate degree
            avg_degree = self.streaming_metadata['num_edges'] * 2 // self.streaming_metadata['num_nodes']
            deg = torch.full((self.streaming_metadata['num_nodes'],), avg_degree, dtype=torch.long)
            model_kwargs.update({'deg': deg})
            if self.config['classification_type'] == 'edge':
                model_kwargs['edge_updates'] = self.config['pna_edge_updates']
        
        # Create model
        model = create_model(self.config['model_type'], self.config['classification_type'], **model_kwargs)
        model = model.to(self.device)
        
        print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
        
        return model
    
    def create_loss_function(self):
        """
        Create loss function with class balancing for imbalanced data
        """
        if self.config['use_class_weights']:
            # Calculate class weights for imbalanced data using approximate ratio
            neg_count = (1 - self.pos_ratio) * self.total_rows
            pos_count = self.pos_ratio * self.total_rows

            # Calculate weights inversely proportional to class frequency
            if pos_count == 0 or neg_count == 0:
                print("WARNING: One of the classes has zero samples in the dataset! Using default weights.", flush=True)
                class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32, device=self.device)
                criterion = nn.CrossEntropyLoss(weight=class_weights)
            else:
                total_samples = self.total_rows
                weight_for_0 = total_samples / (2 * neg_count)
                weight_for_1 = total_samples / (2 * pos_count)

                class_weights = torch.tensor([weight_for_0, weight_for_1], dtype=torch.float32, device=self.device)

                print(f"Using weighted CrossEntropy loss with class weights: [0: {weight_for_0:.2f}, 1: {weight_for_1:.2f}]", flush=True)

                if self.config['focal_loss']:
                    # Focal loss for heavily imbalanced data
                    class FocalLoss(nn.Module):
                        def __init__(self, alpha=0.25, gamma=2.0, weight=None):
                            super().__init__()
                            self.alpha = alpha
                            self.gamma = gamma
                            self.weight = weight

                        def forward(self, logits, targets):
                            ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
                            pt = torch.exp(-ce_loss)
                            focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
                            return focal_loss.mean()

                    criterion = FocalLoss(
                        alpha=self.config['focal_alpha'],
                        gamma=self.config['focal_gamma'],
                        weight=class_weights
                    )
                    print(f"Using Focal Loss (α={self.config['focal_alpha']}, γ={self.config['focal_gamma']})", flush=True)
                else:
                    criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
            print("Using standard CrossEntropy loss", flush=True)

        return criterion
    
    def create_optimizer_and_scheduler(self, model):
        """
        Create optimizer and learning rate scheduler
        """
        # Create optimizer
        if self.config['optimizer'] == 'Adam':
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        elif self.config['optimizer'] == 'AdamW':
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        elif self.config['optimizer'] == 'SGD':
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=self.config['learning_rate'],
                momentum=0.9,
                weight_decay=self.config['weight_decay']
            )
        
        # Create scheduler
        if self.config['scheduler'] == 'ReduceLROnPlateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                patience=self.config['scheduler_patience'],
                factor=self.config['scheduler_factor']
            )
        elif self.config['scheduler'] == 'StepLR':
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=30,
                gamma=0.5
            )
        elif self.config['scheduler'] == 'CosineAnnealingLR':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config['epochs']
            )
        else:
            scheduler = None
        
        print(f"Optimizer: {self.config['optimizer']} (lr={self.config['learning_rate']})", flush=True)
        print(f"Scheduler: {self.config['scheduler'] if scheduler else 'None'}", flush=True)
        
        return optimizer, scheduler
    
    def train_epoch(self, model, train_idx, optimizer, criterion):
        """
        Train for one epoch using streaming approach on ENTIRE dataset
        """
        model.train()
        total_loss = 0
        num_batches = 0
        samples_processed = 0
        
        print(f"Training epoch on ENTIRE dataset (streaming mode)...", flush=True)
        
        if self.config['classification_type'] == 'edge':
            # Edge classification with streaming
            edge_batch_size = self.config['edge_batch_size']
            
            # Create node features once (small memory footprint)
            num_nodes = self.streaming_metadata['num_nodes']
            feature_dim = self.streaming_metadata['feature_dim']
            node_features = torch.randn(num_nodes, feature_dim).to(self.device)  # Initialize random node features
            
            current_idx = 0
            for chunk in self._load_dataset_chunk_generator(chunk_size=5000):  # Smaller chunks for memory efficiency
                # Filter chunk to only training samples
                chunk_size = len(chunk)
                chunk_indices = range(current_idx, current_idx + chunk_size)
                
                # Get training samples from this chunk
                train_mask = [idx in self.current_train_idx for idx in chunk_indices]
                train_chunk = chunk[train_mask]
                
                if len(train_chunk) == 0:
                    current_idx += chunk_size
                    continue
                
                # Process this training chunk in batches
                from_col = 'from_node'
                to_col = 'to_node'
                feature_cols = self.streaming_metadata['feature_cols']
                node_to_idx = self.streaming_metadata['node_to_idx']
                
                for i in range(0, len(train_chunk), edge_batch_size):
                    end_idx = min(i + edge_batch_size, len(train_chunk))
                    batch_chunk = train_chunk.iloc[i:end_idx]
                    
                    # Create batch tensors
                    batch_edge_index = torch.tensor([
                        [node_to_idx[sender] for sender in batch_chunk[from_col]],
                        [node_to_idx[receiver] for receiver in batch_chunk[to_col]]
                    ], dtype=torch.long).to(self.device)
                    
                    batch_edge_attr = torch.tensor(
                        batch_chunk[feature_cols].values, dtype=torch.float
                    ).to(self.device)
                    
                    batch_y = torch.tensor(
                        batch_chunk[self.target_col].values, dtype=torch.long
                    ).to(self.device)
                    
                    # Forward pass
                    optimizer.zero_grad()
                    logits = model(node_features, batch_edge_index, batch_edge_attr)
                    loss = criterion(logits, batch_y)
                    
                    # Backward pass
                    loss.backward()
                    
                    if self.config.get('gradient_clipping', 0) > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.config['gradient_clipping'])
                    
                    optimizer.step()
                    
                    total_loss += loss.item()
                    num_batches += 1
                    samples_processed += len(batch_chunk)
                    
                    # Memory cleanup
                    del batch_edge_index, batch_edge_attr, batch_y, logits, loss
                    
                    if num_batches % 10 == 0:
                        self.clear_gpu_memory()
                        print(f"   Processed {samples_processed:,} training samples in {num_batches} batches", flush=True)
                
                current_idx += chunk_size
            
        else:  # node classification
            # Node classification with streaming
            node_batch_size = self.config['node_batch_size']
            
            # For node classification, we need the full graph structure
            # Create a simplified edge structure for streaming
            print("Creating simplified graph structure for node classification...", flush=True)
            
            current_idx = 0
            for chunk in self._load_dataset_chunk_generator(chunk_size=5000):  # Smaller chunks for memory efficiency
                # Filter chunk to only training samples
                chunk_size = len(chunk)
                chunk_indices = range(current_idx, current_idx + chunk_size)
                
                train_mask = [idx in self.current_train_idx for idx in chunk_indices]
                train_chunk = chunk[train_mask]
                
                if len(train_chunk) == 0:
                    current_idx += chunk_size
                    continue
                
                # Process node features and labels
                feature_cols = self.streaming_metadata['feature_cols']
                
                for i in range(0, len(train_chunk), node_batch_size):
                    end_idx = min(i + node_batch_size, len(train_chunk))
                    batch_chunk = train_chunk.iloc[i:end_idx]
                    
                    # Create batch tensors
                    batch_node_features = torch.tensor(
                        batch_chunk[feature_cols].values, dtype=torch.float
                    ).to(self.device)
                    
                    batch_labels = torch.tensor(
                        batch_chunk[self.target_col].values, dtype=torch.long
                    ).to(self.device)
                    
                    # Create simple edge structure (self-loops for now)
                    batch_size = len(batch_chunk)
                    batch_edge_index = torch.stack([
                        torch.arange(batch_size),
                        torch.arange(batch_size)
                    ]).to(self.device)
                    
                    batch_edge_attr = torch.ones(batch_size, 1).to(self.device)
                    
                    # Forward pass
                    optimizer.zero_grad()
                    logits = model(batch_node_features, batch_edge_index, batch_edge_attr)
                    loss = criterion(logits, batch_labels)
                    
                    # Backward pass
                    loss.backward()
                    
                    if self.config.get('gradient_clipping', 0) > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.config['gradient_clipping'])
                    
                    optimizer.step()
                    
                    total_loss += loss.item()
                    num_batches += 1
                    samples_processed += len(batch_chunk)
                    
                    # Memory cleanup
                    del batch_node_features, batch_labels, batch_edge_index, batch_edge_attr, logits, loss
                    
                    if num_batches % 10 == 0:
                        self.clear_gpu_memory()
                        print(f"   Processed {samples_processed:,} training samples in {num_batches} batches", flush=True)
                
                current_idx += chunk_size
        
        self.clear_gpu_memory()
        avg_loss = total_loss / max(num_batches, 1)
        print(f"Training epoch completed: {samples_processed:,} samples, avg loss: {avg_loss:.4f}", flush=True)
        return avg_loss
    
    def evaluate_model(self, model, val_idx, criterion, prefix=""):
        """
        Evaluate model using streaming approach on ENTIRE dataset
        """
        model.eval()
        
        total_loss = 0
        all_preds = []
        all_probs = []
        all_labels = []
        num_batches = 0
        samples_processed = 0
        
        print(f"Evaluating on ENTIRE validation set (streaming mode)...", flush=True)
        
        with torch.no_grad():
            if self.config['classification_type'] == 'edge':
                # Edge classification with streaming
                edge_batch_size = self.config['edge_batch_size']
                
                # Create node features
                num_nodes = self.streaming_metadata['num_nodes']
                feature_dim = self.streaming_metadata['feature_dim']
                node_features = torch.randn(num_nodes, feature_dim).to(self.device)
                
                current_idx = 0
                for chunk in self._load_dataset_chunk_generator(chunk_size=5000):  # Smaller chunks for memory efficiency
                    # Filter chunk to only validation samples
                    chunk_size = len(chunk)
                    chunk_indices = range(current_idx, current_idx + chunk_size)
                    
                    val_mask = [idx in self.current_val_idx for idx in chunk_indices]
                    val_chunk = chunk[val_mask]
                    
                    if len(val_chunk) == 0:
                        current_idx += chunk_size
                        continue
                    
                    # Process validation chunk in batches
                    from_col = 'from_node'
                    to_col = 'to_node'
                    feature_cols = self.streaming_metadata['feature_cols']
                    node_to_idx = self.streaming_metadata['node_to_idx']
                    
                    for i in range(0, len(val_chunk), edge_batch_size):
                        end_idx = min(i + edge_batch_size, len(val_chunk))
                        batch_chunk = val_chunk.iloc[i:end_idx]
                        
                        # Create batch tensors
                        batch_edge_index = torch.tensor([
                            [node_to_idx[sender] for sender in batch_chunk[from_col]],
                            [node_to_idx[receiver] for receiver in batch_chunk[to_col]]
                        ], dtype=torch.long).to(self.device)
                        
                        batch_edge_attr = torch.tensor(
                            batch_chunk[feature_cols].values, dtype=torch.float
                        ).to(self.device)
                        
                        batch_y = torch.tensor(
                            batch_chunk[self.target_col].values, dtype=torch.long
                        ).to(self.device)
                        
                        # Forward pass
                        logits = model(node_features, batch_edge_index, batch_edge_attr)
                        loss = criterion(logits, batch_y)
                        
                        total_loss += loss.item()
                        num_batches += 1
                        samples_processed += len(batch_chunk)
                        
                        # Get predictions and probabilities
                        if self.config['num_classes'] == 2:
                            probs = torch.softmax(logits, dim=1)[:, 1]
                            preds = logits.argmax(dim=1)
                        else:
                            probs = torch.softmax(logits, dim=1)
                            preds = logits.argmax(dim=1)
                        
                        # Store results
                        all_preds.append(preds.cpu().numpy())
                        all_probs.append(probs.cpu().numpy())
                        all_labels.append(batch_y.cpu().numpy())
                        
                        # Memory cleanup
                        del batch_edge_index, batch_edge_attr, batch_y, logits, loss, preds, probs
                        
                        if num_batches % 10 == 0:
                            self.clear_gpu_memory()
                    
                    current_idx += chunk_size
                    
            else:  # node classification
                # Node classification with streaming
                node_batch_size = self.config['node_batch_size']
                
                current_idx = 0
                for chunk in self._load_dataset_chunk_generator(chunk_size=10000):
                    # Filter chunk to only validation samples
                    chunk_size = len(chunk)
                    chunk_indices = range(current_idx, current_idx + chunk_size)
                    
                    val_mask = [idx in self.current_val_idx for idx in chunk_indices]
                    val_chunk = chunk[val_mask]
                    
                    if len(val_chunk) == 0:
                        current_idx += chunk_size
                        continue
                    
                    # Process validation chunk
                    feature_cols = self.streaming_metadata['feature_cols']
                    
                    for i in range(0, len(val_chunk), node_batch_size):
                        end_idx = min(i + node_batch_size, len(val_chunk))
                        batch_chunk = val_chunk.iloc[i:end_idx]
                        
                        # Create batch tensors
                        batch_node_features = torch.tensor(
                            batch_chunk[feature_cols].values, dtype=torch.float
                        ).to(self.device)
                        
                        batch_labels = torch.tensor(
                            batch_chunk[self.target_col].values, dtype=torch.long
                        ).to(self.device)
                        
                        # Create simple edge structure
                        batch_size = len(batch_chunk)
                        batch_edge_index = torch.stack([
                            torch.arange(batch_size),
                            torch.arange(batch_size)
                        ]).to(self.device)
                        
                        batch_edge_attr = torch.ones(batch_size, 1).to(self.device)
                        
                        # Forward pass
                        logits = model(batch_node_features, batch_edge_index, batch_edge_attr)
                        loss = criterion(logits, batch_labels)
                        
                        total_loss += loss.item()
                        num_batches += 1
                        samples_processed += len(batch_chunk)
                        
                        # Get predictions and probabilities
                        if self.config['num_classes'] == 2:
                            probs = torch.softmax(logits, dim=1)[:, 1]
                            preds = logits.argmax(dim=1)
                        else:
                            probs = torch.softmax(logits, dim=1)
                            preds = logits.argmax(dim=1)
                        
                        # Store results
                        all_preds.append(preds.cpu().numpy())
                        all_probs.append(probs.cpu().numpy())
                        all_labels.append(batch_labels.cpu().numpy())
                        
                        # Memory cleanup
                        del batch_node_features, batch_labels, batch_edge_index, batch_edge_attr, logits, loss, preds, probs
                        
                        if num_batches % 10 == 0:
                            self.clear_gpu_memory()
                    
                    current_idx += chunk_size
        
        self.clear_gpu_memory()
        
        # Combine results
        if all_labels:
            y_true = np.concatenate(all_labels)
            y_pred = np.concatenate(all_preds)
            y_probs = np.concatenate(all_probs)
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_true, y_pred, y_probs, prefix)
            metrics[f'{prefix}loss'] = total_loss / max(num_batches, 1)
            
            print(f"Evaluation completed: {samples_processed:,} samples, avg loss: {metrics[f'{prefix}loss']:.4f}", flush=True)
        else:
            # No validation samples found
            metrics = {f'{prefix}loss': float('inf'), f'{prefix}accuracy': 0.0, 
                      f'{prefix}precision': 0.0, f'{prefix}recall': 0.0, 
                      f'{prefix}f1': 0.0, f'{prefix}auc': 0.0}
        
        return metrics
    
    def _calculate_metrics(self, y_true, y_pred, y_probs, prefix=""):
        """
        Calculate comprehensive classification metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics[f'{prefix}accuracy'] = accuracy_score(y_true, y_pred)
        metrics[f'{prefix}precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
        metrics[f'{prefix}recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
        metrics[f'{prefix}f1'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
        
        # AUC-ROC (for binary classification)
        try:
            if len(np.unique(y_true)) == 2:
                metrics[f'{prefix}auc'] = roc_auc_score(y_true, y_probs)
            else:
                metrics[f'{prefix}auc'] = 0.0
        except:
            metrics[f'{prefix}auc'] = 0.0
        
        return metrics
    
    def train_model_cv(self):
        """
        Train model with cross-validation using streaming approach on ENTIRE dataset
        """
        print("Starting cross-validation training on ENTIRE dataset (streaming mode)...", flush=True)
        print(f"Configuration: {self.config['model_type']} | {self.config['classification_type']} | "
              f"{self.config['autoencoder_type']}{self.config['latent_dim']}d", flush=True)
        print(f"Total dataset rows: {self.total_rows:,}", flush=True)
        
        # Initialize results storage
        cv_results = []
        fold_models = []
        
        # Training loop for each fold
        for fold, (train_idx, val_idx) in enumerate(self.cv_splits):
            print(f"\n{'='*50}")
            print(f"FOLD {fold + 1}/{len(self.cv_splits)}", flush=True)
            print(f"{'='*50}")
            
            # Create data loaders for this fold (streaming approach)
            train_data, val_data = self.create_data_loaders(train_idx, val_idx)
            
            # Create fresh model for this fold
            model = self.create_model()
            
            # Create loss function, optimizer, and scheduler
            criterion = self.create_loss_function()
            optimizer, scheduler = self.create_optimizer_and_scheduler(model)
            
            # Training variables
            best_val_loss = float('inf')
            best_val_f1 = 0.0
            patience_counter = 0
            best_model_state = None
            fold_history = {
                'train_loss': [], 'val_loss': [], 'val_accuracy': [], 
                'val_precision': [], 'val_recall': [], 'val_f1': [], 'val_auc': []
            }
            
            print(f"Training set: {len(train_idx):,} samples", flush=True)
            print(f"Validation set: {len(val_idx):,} samples", flush=True)
            
            # Training loop
            for epoch in range(self.config['epochs']):
                epoch_start = time.time()
                
                # Train
                train_loss = self.train_epoch(model, train_idx, optimizer, criterion)
                
                # Validate
                if epoch % self.config['validate_every'] == 0:
                    val_metrics = self.evaluate_model(model, val_idx, criterion, prefix='val_')
                    
                    # Update history
                    fold_history['train_loss'].append(train_loss)
                    for key, value in val_metrics.items():
                        if key in fold_history:
                            fold_history[key].append(value)
                    
                    # Learning rate scheduling
                    if scheduler and self.config['scheduler'] == 'ReduceLROnPlateau':
                        scheduler.step(val_metrics['val_loss'])
                    elif scheduler:
                        scheduler.step()
                    
                    # Early stopping logic
                    if val_metrics['val_f1'] > best_val_f1:
                        best_val_f1 = val_metrics['val_f1']
                        best_val_loss = val_metrics['val_loss']
                        patience_counter = 0
                        if self.config['save_best_model']:
                            best_model_state = model.state_dict().copy()
                    else:
                        patience_counter += 1
                    
                    # Print progress
                    if epoch % self.config['print_every'] == 0:
                        epoch_time = time.time() - epoch_start
                        print(f"Epoch {epoch:3d}: Train Loss: {train_loss:.4f} | "
                              f"Val Loss: {val_metrics['val_loss']:.4f} | "
                              f"Val F1: {val_metrics['val_f1']:.4f} | "
                              f"Time: {epoch_time:.1f}s", flush=True)
                    
                    # Early stopping
                    if patience_counter >= self.config['patience']:
                        print(f"Early stopping triggered at epoch {epoch}", flush=True)
                        break
            
            # Load best model state
            if self.config['save_best_model'] and best_model_state is not None:
                model.load_state_dict(best_model_state)
            
            # Final evaluation
            final_metrics = self.evaluate_model(model, val_idx, criterion, prefix='')
            final_metrics['fold'] = fold + 1
            final_metrics['best_epoch'] = len(fold_history['val_f1'])
            cv_results.append(final_metrics)
            fold_models.append(model.state_dict().copy() if self.config['save_best_model'] else None)
            
            print(f"\nFold {fold + 1} completed!", flush=True)
            print(f"   Best F1: {final_metrics['f1']:.4f}", flush=True)
            print(f"   Best AUC: {final_metrics['auc']:.4f}", flush=True)
            print(f"   Best Loss: {final_metrics['loss']:.4f}", flush=True)
        
        self.cv_results = cv_results
        self.fold_models = fold_models
        
        return cv_results, fold_models
    
    def summarize_cv_results(self):
        """
        Summarize cross-validation results
        """
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION RESULTS SUMMARY", flush=True)
        print(f"{'='*60}")
        
        # Convert to DataFrame for easy analysis
        results_df = pd.DataFrame(self.cv_results)
        
        # Calculate mean and std for each metric
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'loss']
        
        print(f"\nModel: {self.config['model_type']} | Classification: {self.config['classification_type']}", flush=True)
        print(f"Dataset: {self.config['autoencoder_type']}{self.config['latent_dim']}d", flush=True)
        print(f"Folds: {len(self.cv_results)}", flush=True)
        
        print(f"\n{'Metric':<12} {'Mean':<8} {'Std':<8} {'Min':<8} {'Max':<8}")
        print("-" * 50)
        
        for metric in metrics:
            if metric in results_df.columns:
                mean_val = results_df[metric].mean()
                std_val = results_df[metric].std()
                min_val = results_df[metric].min()
                max_val = results_df[metric].max()
                
                print(f"{metric.capitalize():<12} {mean_val:<8.4f} {std_val:<8.4f} {min_val:<8.4f} {max_val:<8.4f}")
        
        # Detailed fold results
        print(f"\nDetailed Results by Fold:", flush=True)
        print(results_df[['fold'] + metrics].round(4).to_string(index=False), flush=True)
        
        self.results_summary = results_df
        return results_df
    
    def save_training_results(self):
        """
        Save training results and models to organized Models/IBM/Small/ structure
        """
        # Create comprehensive model name with all important parameters including architecture-specific hyperparams
        model_base = (
            f"{self.config['model_type']}_"
            f"{self.config['autoencoder_type']}{self.config['latent_dim']}d_"
            f"h{self.config['hidden_dim']}_"
            f"lr{self.config['learning_rate']}_"
            f"e{self.config['epochs']}_"
            f"{self.config['data_split_strategy']}_"
            f"cv{self.config['cv_folds']}_"
            f"{self.config['optimizer'].lower()}_"
            f"bs{self.config.get('edge_batch_size' if self.config['classification_type'] == 'edge' else 'node_batch_size')}"
        )
        
        # Add architecture-specific hyperparameters with abbreviations
        arch_params = ""
        if self.config['model_type'] == 'GAT':
            arch_params = f"_h{self.config['gat_heads']}_eu{int(self.config['gat_edge_updates'])}"
        elif self.config['model_type'] == 'RGCN':
            arch_params = f"_rel{self.config['rgcn_num_relations']}_b{self.config['rgcn_num_bases']}_eu{int(self.config['rgcn_edge_updates'])}"
        elif self.config['model_type'] == 'GINE':
            arch_params = f"_eu{int(self.config['gine_edge_updates'])}"
        elif self.config['model_type'] == 'PNA':
            agg_abbrev = "".join([a[0] for a in self.config['pna_aggregators']])  # e.g., "mmms" for mean,min,max,std
            scl_abbrev = "".join([s[0] for s in self.config['pna_scalers']])     # e.g., "iaa" for identity,amplification,attenuation
            arch_params = f"_ag{agg_abbrev}_sc{scl_abbrev}_eu{int(self.config['pna_edge_updates'])}"
        
        model_name = model_base + arch_params
        
        # Create save directory based on classification type
        classification_folder = self.config['classification_type'].capitalize()  # 'Edge' or 'Node' 
        save_dir = os.path.join(
            "Models", "IBM", "Small", classification_folder,
            model_name
        )
        os.makedirs(save_dir, exist_ok=True)
        
        # Save CV results
        results_path = os.path.join(save_dir, "cv_results.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(self.cv_results, f)
        
        # Save results summary as CSV
        summary_path = os.path.join(save_dir, "results_summary.csv")
        self.results_summary.to_csv(summary_path, index=False)
        
        # Save models
        if self.config['save_best_model']:
            for i, model_state in enumerate(self.fold_models):
                if model_state is not None:
                    model_path = os.path.join(save_dir, f"fold_{i+1}_model.pth")
                    torch.save(model_state, model_path)
            print(f"Saved {len([m for m in self.fold_models if m is not None])} fold models", flush=True)
            
            # Also save the best overall model (highest F1 score across all folds)
            if self.cv_results:
                best_fold_idx = max(range(len(self.cv_results)), key=lambda i: self.cv_results[i]['f1'])
                best_model_state = self.fold_models[best_fold_idx]
                if best_model_state is not None:
                    best_model_path = os.path.join(save_dir, "best_overall_model.pth")
                    torch.save(best_model_state, best_model_path)
                    print(f"Saved best overall model from fold {best_fold_idx + 1} (F1: {self.cv_results[best_fold_idx]['f1']:.4f})", flush=True)
        
        # Save config with detailed parameter info
        config_path = os.path.join(save_dir, "config.json")
        with open(config_path, 'w') as f:
            # Convert torch.device to string for JSON serialization
            config_save = self.config.copy()
            config_save['device'] = str(config_save['device'])
            json.dump(config_save, f, indent=2)
        
        # Save human-readable parameter summary
        params_summary_path = os.path.join(save_dir, "model_parameters.txt")
        with open(params_summary_path, 'w') as f:
            f.write(f"Model Training Parameters Summary\n")
            f.write(f"{'='*50}\n")
            f.write(f"Model Type: {self.config['model_type']}\n")
            f.write(f"Classification: {self.config['classification_type']}\n")
            f.write(f"Dataset: {self.config['autoencoder_type']}{self.config['latent_dim']}d\n")
            f.write(f"Hidden Dimension: {self.config['hidden_dim']}\n")
            f.write(f"Learning Rate: {self.config['learning_rate']}\n")
            f.write(f"Epochs: {self.config['epochs']}\n")
            f.write(f"Optimizer: {self.config['optimizer']}\n")
            f.write(f"Scheduler: {self.config['scheduler']}\n")
            f.write(f"Data Split Strategy: {self.config['data_split_strategy']}\n")
            f.write(f"CV Folds: {self.config['cv_folds']}\n")
            f.write(f"Batch Size (Edge): {self.config['edge_batch_size']}\n")
            f.write(f"Batch Size (Node): {self.config['node_batch_size']}\n")
            f.write(f"Use Class Weights: {self.config['use_class_weights']}\n")
            f.write(f"Gradient Clipping: {self.config['gradient_clipping']}\n")
            f.write(f"Dropout: {self.config['dropout']}\n")
            f.write(f"Weight Decay: {self.config['weight_decay']}\n")
            
            # Architecture-specific parameters
            f.write(f"\n--- Architecture-Specific Parameters ---\n")
            if self.config['model_type'] == 'GAT':
                f.write(f"GAT Heads: {self.config['gat_heads']}\n")
                f.write(f"GAT Edge Updates: {self.config['gat_edge_updates']}\n")
            elif self.config['model_type'] == 'RGCN':
                f.write(f"RGCN Relations: {self.config['rgcn_num_relations']}\n")
                f.write(f"RGCN Bases: {self.config['rgcn_num_bases']}\n")
                f.write(f"RGCN Edge Updates: {self.config['rgcn_edge_updates']}\n")
            elif self.config['model_type'] == 'GINE':
                f.write(f"GINE Edge Updates: {self.config['gine_edge_updates']}\n")
            elif self.config['model_type'] == 'PNA':
                f.write(f"PNA Aggregators: {self.config['pna_aggregators']}\n")
                f.write(f"PNA Scalers: {self.config['pna_scalers']}\n")
                f.write(f"PNA Edge Updates: {self.config['pna_edge_updates']}\n")
            
            f.write(f"\nRandom Seed: {self.config['random_seed']}\n")
            f.write(f"Total Samples: {self.total_rows:,}\n")
        
        print(f"Results saved to: {save_dir}", flush=True)
        print(f"Model name: {model_name}", flush=True)
        return save_dir


def get_default_config():
    """
    Get default configuration for training on ENTIRE dataset
    """
    return {
        # === EXPERIMENT SETTINGS ===
        'experiment_name': 'AML_GNN_ENTIRE_Dataset',
        'model_type': 'GAT',  # ['GAT', 'GINE', 'RGCN', 'PNA']
        'classification_type': 'edge',  # ['edge', 'node']
        'autoencoder_type': 'ae',  # ['ae', 'vae']
        'latent_dim': 32,  # [32, 48, 64]
        
        # === DATASET SETTINGS ===
        'dataset_dir': './Datasets/Processed/IBM/Small/',  # Base directory - will be extended based on classification_type
        'data_split_strategy': 'auto',  # Will be set automatically based on classification type
        'cv_folds': 3,  # Reduced to 3 folds for faster training on cluster
        
        # === MEMORY MANAGEMENT FOR ENTIRE DATASET ===
        'edge_batch_size': 512,   # Further reduced for cluster stability
        'node_batch_size': 256,   # Further reduced for cluster stability
        'clear_cache_every': 5,   # More frequent cache clearing
        
        # === MODEL ARCHITECTURE ===
        'hidden_dim': 128,
        'num_gnn_layers': 3,
        'num_classes': 2,
        'dropout': 0.3,
        'final_dropout': 0.5,
        
        # GAT-specific parameters
        'gat_heads': 4,
        'gat_edge_updates': True,
        
        # RGCN-specific parameters  
        'rgcn_num_relations': 8,
        'rgcn_num_bases': 4,
        'rgcn_edge_updates': True,
        
        # GINE-specific parameters
        'gine_edge_updates': False,
        
        # PNA-specific parameters
        'pna_aggregators': ['mean', 'min', 'max', 'std'],
        'pna_scalers': ['identity', 'amplification', 'attenuation'],
        'pna_edge_updates': True,
        
        # === TRAINING HYPERPARAMETERS ===
        'learning_rate': 0.001,
        'weight_decay': 5e-4,
        'batch_size': 512,
        'epochs': 50,  # Reduced for ENTIRE dataset training efficiency and time limits
        'patience': 10,  # Reduced patience for large dataset training
        'min_delta': 1e-4,
        
        # === OPTIMIZATION ===
        'optimizer': 'Adam',  # ['Adam', 'AdamW', 'SGD']
        'scheduler': 'ReduceLROnPlateau',  # ['ReduceLROnPlateau', 'StepLR', 'CosineAnnealingLR']
        'scheduler_patience': 8,
        'scheduler_factor': 0.5,
        'gradient_clipping': 1.0,
        
        # === IMBALANCED DATA HANDLING ===
        'use_class_weights': True,
        'pos_weight_multiplier': 10.0,  # For highly imbalanced data
        'focal_loss': False,
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        
        # === HARDWARE ===
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_workers': 2,  # Reduced for memory efficiency with ENTIRE dataset
        'pin_memory': True,
        
        # === MONITORING ===
        'print_every': 5,   # More frequent printing for ENTIRE dataset progress
        'validate_every': 2,  # More frequent validation for ENTIRE dataset
        'save_best_model': True,
        
        # === REPRODUCIBILITY ===
        'random_seed': 42,
        'deterministic': True,
    }


def main():
    """
    Main training function using streaming approach for ENTIRE dataset
    """
    print("PYTHON SCRIPT STARTED - main() function called!", flush=True)
    print(f"Python version: {sys.version}", flush=True)
    print(f"Current working directory: {os.getcwd()}", flush=True)
    
    parser = argparse.ArgumentParser(description='Train GNN for Anti-Money Laundering Detection on ENTIRE Dataset')
    parser.add_argument('--model_type', type=str, default='GAT', 
                        choices=['GAT', 'GINE', 'RGCN', 'PNA'],
                        help='GNN model type')
    parser.add_argument('--classification_type', type=str, default='edge',
                        choices=['edge', 'node'],
                        help='Classification type: edge or node level')
    parser.add_argument('--autoencoder_type', type=str, default='ae',
                        choices=['ae', 'vae'],
                        help='Autoencoder type')
    parser.add_argument('--latent_dim', type=int, default=32,
                        choices=[16, 32, 48, 64],
                        help='Latent dimension')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension')
    parser.add_argument('--cv_folds', type=int, default=3,
                        help='Number of CV folds')
    parser.add_argument('--data_split_strategy', type=str, default='auto',
                        choices=['stratified', 'temporal', 'random', 'auto'],
                        help='Data splitting strategy (auto: stratified for better class balance)')
    parser.add_argument('--edge_batch_size', type=int, default=512,
                        help='Number of edges to process per batch (optimized for cluster stability)')
    parser.add_argument('--node_batch_size', type=int, default=256,
                        help='Number of nodes to process per batch (optimized for cluster stability)')
    
    # Architecture-specific parameters
    # GAT parameters
    parser.add_argument('--gat_heads', type=int, default=4,
                        help='Number of attention heads for GAT')
    parser.add_argument('--gat_edge_updates', type=str, default='True',
                        choices=['True', 'False'],
                        help='Enable edge updates for GAT')
    
    # RGCN parameters
    parser.add_argument('--rgcn_num_relations', type=int, default=8,
                        help='Number of relations for RGCN')
    parser.add_argument('--rgcn_num_bases', type=int, default=4,
                        help='Number of bases for RGCN')
    parser.add_argument('--rgcn_edge_updates', type=str, default='True',
                        choices=['True', 'False'],
                        help='Enable edge updates for RGCN')
    
    # GINE parameters
    parser.add_argument('--gine_edge_updates', type=str, default='False',
                        choices=['True', 'False'],
                        help='Enable edge updates for GINE')
    
    # PNA parameters
    parser.add_argument('--pna_aggregators', type=str, default='mean,min,max,std',
                        help='Comma-separated list of aggregators for PNA')
    parser.add_argument('--pna_scalers', type=str, default='identity,amplification,attenuation',
                        help='Comma-separated list of scalers for PNA')
    parser.add_argument('--pna_edge_updates', type=str, default='True',
                        choices=['True', 'False'],
                        help='Enable edge updates for PNA')
    
    args = parser.parse_args()
    
    # Convert string arguments to appropriate types
    if hasattr(args, 'pna_aggregators') and isinstance(args.pna_aggregators, str):
        args.pna_aggregators = args.pna_aggregators.split(',')
    if hasattr(args, 'pna_scalers') and isinstance(args.pna_scalers, str):
        args.pna_scalers = args.pna_scalers.split(',')
    
    # Convert string boolean arguments to actual booleans
    if hasattr(args, 'gat_edge_updates'):
        args.gat_edge_updates = args.gat_edge_updates == 'True'
    if hasattr(args, 'rgcn_edge_updates'):
        args.rgcn_edge_updates = args.rgcn_edge_updates == 'True'
    if hasattr(args, 'gine_edge_updates'):
        args.gine_edge_updates = args.gine_edge_updates == 'True'
    if hasattr(args, 'pna_edge_updates'):
        args.pna_edge_updates = args.pna_edge_updates == 'True'
    
    # Get default config and update with args
    config = get_default_config()
    config.update(vars(args))
    
    print("="*80, flush=True)
    print("GNN Training for Anti-Money Laundering Detection on ENTIRE DATASET", flush=True)
    print("="*80, flush=True)
    print(f"Configuration:", flush=True)
    for key, value in config.items():
        print(f"   {key}: {value}", flush=True)
    print("="*80, flush=True)
    
    try:
        # Initialize trainer
        print("Initializing GNN Trainer...", flush=True)
        trainer = GNNTrainer(config)
        
        # Load and prepare data using streaming approach
        print("\n" + "="*50)
        print("LOADING ENTIRE DATASET")
        print("="*50)
        trainer.load_dataset()
        
        print("\n" + "="*50)
        print("PREPARING GRAPH DATA FROM ENTIRE DATASET")
        print("="*50)
        trainer.prepare_graph_data()
        
        print("\n" + "="*50)
        print("CREATING CV SPLITS FOR ENTIRE DATASET")
        print("="*50)
        trainer.create_cv_splits()
        
        # Train model on ENTIRE dataset
        print("\n" + "="*50)
        print("TRAINING ON ENTIRE DATASET")
        print("="*50)
        cv_results, fold_models = trainer.train_model_cv()
        
        # Summarize results
        print("\n" + "="*50)
        print("SUMMARIZING RESULTS")
        print("="*50)
        results_summary = trainer.summarize_cv_results()
        
        # Save results
        print("\n" + "="*50)
        print("SAVING RESULTS")
        print("="*50)
        save_dir = trainer.save_training_results()
        
        print(f"\n" + "="*80, flush=True)
        print(f"TRAINING COMPLETED SUCCESSFULLY ON ENTIRE DATASET!", flush=True)
        print(f"="*80, flush=True)
        print(f"Dataset: {config['autoencoder_type']}{config['latent_dim']}d ({config['classification_type']} classification)", flush=True)
        print(f"Model: {config['model_type']}", flush=True)
        print(f"Total samples processed: {trainer.total_rows:,}", flush=True)
        print(f"Average F1 Score: {results_summary['f1'].mean():.4f} ± {results_summary['f1'].std():.4f}", flush=True)
        print(f"Average AUC Score: {results_summary['auc'].mean():.4f} ± {results_summary['auc'].std():.4f}", flush=True)
        print(f"Results saved to: {save_dir}", flush=True)
        print(f"="*80, flush=True)
        
    except Exception as e:
        print(f"ERROR: Training failed with exception:", flush=True)
        print(f"Exception type: {type(e).__name__}", flush=True)
        print(f"Exception message: {str(e)}", flush=True)
        import traceback
        print("Full traceback:", flush=True)
        traceback.print_exc()
        raise e


if __name__ == "__main__":
    print("=== STARTING MAIN EXECUTION ===", flush=True)
    main()
    print("=== MAIN EXECUTION COMPLETED ===", flush=True)