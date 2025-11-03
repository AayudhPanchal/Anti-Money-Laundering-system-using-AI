"""
GNN Models for Anti-Money Laundering Detection

This module implements 4 different GNN architectures (GAT, GCN, RGCN, PNA) 
for both node-level and edge-level classification in money laundering detection.

Based on IBM Multi-GNN implementation with adaptations for AML use case.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, Dropout
from torch_geometric.nn import GATConv, GCNConv, RGCNConv, PNAConv
from torch_geometric.nn import BatchNorm, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
import logging
from typing import Optional, List


# =============================================================================
# Base Classes for Node and Edge Level Classification
# =============================================================================

class BaseNodeGNN(nn.Module):
    """Base class for node-level GNN models"""
    
    def __init__(self, num_features: int, n_classes: int = 2, n_hidden: int = 100, 
                 num_gnn_layers: int = 3, dropout: float = 0.2, final_dropout: float = 0.5):
        super().__init__()
        self.num_features = num_features
        self.n_classes = n_classes
        self.n_hidden = n_hidden
        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout
        self.final_dropout = final_dropout
        
    def forward_node_classification(self, x: torch.Tensor, edge_index: torch.Tensor, 
                                  edge_attr: Optional[torch.Tensor] = None, 
                                  batch: Optional[torch.Tensor] = None):
        """Forward pass for node classification - to be implemented by subclasses"""
        raise NotImplementedError


class BaseEdgeGNN(nn.Module):
    """Base class for edge-level GNN models"""
    
    def __init__(self, num_features: int, edge_dim: int, n_classes: int = 2, 
                 n_hidden: int = 100, num_gnn_layers: int = 3, 
                 dropout: float = 0.2, final_dropout: float = 0.5):
        super().__init__()
        self.num_features = num_features
        self.edge_dim = edge_dim
        self.n_classes = n_classes
        self.n_hidden = n_hidden
        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout
        self.final_dropout = final_dropout
        
    def forward_edge_classification(self, x: torch.Tensor, edge_index: torch.Tensor, 
                                  edge_attr: torch.Tensor):
        """Forward pass for edge classification - to be implemented by subclasses"""
        raise NotImplementedError


# =============================================================================
# GATe (Graph Attention Network with Edge updates) Models
# =============================================================================

class GATNodeClassifier(BaseNodeGNN):
    """
    Graph Attention Network for Node-level Money Laundering Detection
    Based on GATe architecture adapted for node classification
    """
    
    def __init__(self, num_features: int = 16, n_classes: int = 2, n_hidden: int = 100,
                 num_gnn_layers: int = 3, n_heads: int = 4, dropout: float = 0.2, 
                 final_dropout: float = 0.5, edge_dim: int = 19):
        super().__init__(num_features, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        # GAT specific code - ensure hidden dimension is divisible by number of heads
        tmp_out = n_hidden // n_heads
        self.n_hidden = tmp_out * n_heads
        self.n_heads = n_heads
        self.dropout = dropout
        self.final_dropout = final_dropout
        
        # Embedding layers
        self.node_emb = nn.Linear(num_features, self.n_hidden)
        self.edge_emb = nn.Linear(edge_dim, self.n_hidden)
        
        # GAT layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_gnn_layers):
            conv = GATConv(self.n_hidden, tmp_out, self.n_heads, concat=True, 
                          dropout=self.dropout, add_self_loops=True, edge_dim=self.n_hidden)
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(self.n_hidden))
        
        # Final classification layer for nodes
        self.mlp = nn.Sequential(
            Linear(self.n_hidden, 50), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(25, n_classes)
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None, 
                batch: Optional[torch.Tensor] = None):
        """Forward pass for node classification"""
        x = self.node_emb(x)
        if edge_attr is not None:
            edge_attr = self.edge_emb(edge_attr)
        
        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, edge_index, edge_attr)))) / 2
        
        return self.mlp(x)


class GATEdgeClassifier(BaseEdgeGNN):
    """
    Graph Attention Network for Edge-level Money Laundering Detection
    Based on GATe architecture from your code
    """
    
    def __init__(self, num_features: int = 16, edge_dim: int = 19, n_classes: int = 2,
                 n_hidden: int = 100, num_gnn_layers: int = 3, n_heads: int = 4,
                 edge_updates: bool = True, dropout: float = 0.2, final_dropout: float = 0.5):
        super().__init__(num_features, edge_dim, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        # GAT specific code
        tmp_out = n_hidden // n_heads
        self.n_hidden = tmp_out * n_heads
        self.n_heads = n_heads
        self.num_gnn_layers = num_gnn_layers
        self.edge_updates = edge_updates
        self.dropout = dropout
        self.final_dropout = final_dropout
        
        self.node_emb = nn.Linear(num_features, self.n_hidden)
        self.edge_emb = nn.Linear(edge_dim, self.n_hidden)
        
        self.convs = nn.ModuleList()
        self.emlps = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(self.num_gnn_layers):
            conv = GATConv(self.n_hidden, tmp_out, self.n_heads, concat=True, 
                          dropout=self.dropout, add_self_loops=True, edge_dim=self.n_hidden)
            if self.edge_updates: 
                self.emlps.append(nn.Sequential(
                    nn.Linear(3 * self.n_hidden, self.n_hidden),
                    nn.ReLU(),
                    nn.Linear(self.n_hidden, self.n_hidden),
                ))
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(self.n_hidden))
                
        self.mlp = nn.Sequential(
            Linear(self.n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(25, n_classes)
        )
            
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        """Forward pass for edge classification"""
        src, dst = edge_index
        
        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)
        
        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, edge_index, edge_attr)))) / 2
            if self.edge_updates:
                edge_attr = edge_attr + self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)) / 2
                    
        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        
        return self.mlp(x)


# =============================================================================
# GINe (Graph Isomorphism Network with Edge features) Models
# =============================================================================

class GINNodeClassifier(BaseNodeGNN):
    """
    Graph Isomorphism Network for Node-level Money Laundering Detection
    Based on GINe architecture adapted for node classification
    """
    
    def __init__(self, num_features: int = 16, n_classes: int = 2, n_hidden: int = 100,
                 num_gnn_layers: int = 3, dropout: float = 0.2, final_dropout: float = 0.5,
                 edge_dim: int = 19):
        super().__init__(num_features, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        self.n_hidden = n_hidden
        self.num_gnn_layers = num_gnn_layers
        self.final_dropout = final_dropout
        self.edge_dim = edge_dim

        self.node_emb = nn.Linear(num_features, n_hidden)
        # Only create edge embedding if edge_dim > 0
        if edge_dim > 0:
            self.edge_emb = nn.Linear(edge_dim, n_hidden)
        else:
            self.edge_emb = None

        from torch_geometric.nn import GINEConv, GINConv
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(self.num_gnn_layers):
            # For node classification, prefer GINConv (no edge features) for simplicity
            # Only use GINEConv if edge features are specifically required
            if edge_dim > 0 and hasattr(self, 'use_edge_features') and self.use_edge_features:
                # Use GINEConv for edge features (only when explicitly requested)
                conv = GINEConv(nn.Sequential(
                    nn.Linear(self.n_hidden, self.n_hidden), 
                    nn.ReLU(), 
                    nn.Linear(self.n_hidden, self.n_hidden)
                    ), edge_dim=self.n_hidden)
            else:
                # Use regular GINConv for node classification (default)
                conv = GINConv(nn.Sequential(
                    nn.Linear(self.n_hidden, self.n_hidden), 
                    nn.ReLU(), 
                    nn.Linear(self.n_hidden, self.n_hidden)
                    ))
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(n_hidden))

        # Node classification MLP
        self.mlp = nn.Sequential(
            Linear(n_hidden, 50), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(25, n_classes)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None, 
                batch: Optional[torch.Tensor] = None):
        """Forward pass for node classification"""
        # Input validation
        if x is None:
            raise ValueError("Input node features (x) cannot be None")
        if edge_index is None:
            raise ValueError("Edge index cannot be None")
            
        x = self.node_emb(x)
        
        # For node classification, we use GINConv by default (no edge attributes needed)
        for i in range(self.num_gnn_layers):
            # Check if this layer needs edge attributes
            if hasattr(self.convs[i], 'edge_dim'):
                # This is GINEConv - requires edge attributes
                if edge_attr is None:
                    # Create dummy edge attributes of the right size
                    num_edges = edge_index.size(1)
                    edge_attr = torch.zeros(num_edges, self.n_hidden, 
                                          device=x.device, dtype=x.dtype)
                elif self.edge_emb is not None:
                    edge_attr = self.edge_emb(edge_attr)
                x_conv = self.convs[i](x, edge_index, edge_attr)
            else:
                # This is GINConv - no edge attributes needed
                x_conv = self.convs[i](x, edge_index)
            
            # Apply batch norm and residual connection
            x = (x + F.relu(self.batch_norms[i](x_conv))) / 2

        return self.mlp(x)


class GINEdgeClassifier(BaseEdgeGNN):
    """
    Graph Isomorphism Network for Edge-level Money Laundering Detection
    Based on GINe architecture from your code
    """
    
    def __init__(self, num_features: int = 16, edge_dim: int = 19, n_classes: int = 2,
                 n_hidden: int = 100, num_gnn_layers: int = 3, edge_updates: bool = False,
                 residual: bool = True, dropout: float = 0.0, final_dropout: float = 0.5):
        super().__init__(num_features, edge_dim, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        self.n_hidden = n_hidden
        self.num_gnn_layers = num_gnn_layers
        self.edge_updates = edge_updates
        self.final_dropout = final_dropout

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        from torch_geometric.nn import GINEConv
        self.convs = nn.ModuleList()
        self.emlps = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(self.num_gnn_layers):
            conv = GINEConv(nn.Sequential(
                nn.Linear(self.n_hidden, self.n_hidden), 
                nn.ReLU(), 
                nn.Linear(self.n_hidden, self.n_hidden)
                ), edge_dim=self.n_hidden)
            if self.edge_updates: 
                self.emlps.append(nn.Sequential(
                    nn.Linear(3 * self.n_hidden, self.n_hidden),
                    nn.ReLU(),
                    nn.Linear(self.n_hidden, self.n_hidden),
                ))
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(n_hidden))

        self.mlp = nn.Sequential(
            Linear(n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(25, n_classes)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        """Forward pass for edge classification"""
        src, dst = edge_index

        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)

        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, edge_index, edge_attr)))) / 2
            if self.edge_updates: 
                edge_attr = edge_attr + self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)) / 2

        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        
        return self.mlp(x)


# =============================================================================
# RGCN (Relational Graph Convolutional Network) Models
# =============================================================================

class RGCNNodeClassifier(BaseNodeGNN):
    """
    Relational Graph Convolutional Network for Node-level Money Laundering Detection
    Handles multiple edge types/relations
    """
    
    def __init__(self, num_features: int = 16, n_classes: int = 2, n_hidden: int = 100,
                 num_gnn_layers: int = 3, num_relations: int = 8, edge_dim: int = 19,
                 dropout: float = 0.0, final_dropout: float = 0.5, n_bases: int = -1):
        super().__init__(num_features, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        self.num_features = num_features
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.n_classes = n_classes
        self.num_relations = num_relations
        self.n_bases = n_bases if n_bases > 0 else num_relations

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        for _ in range(self.num_gnn_layers):
            conv = RGCNConv(self.n_hidden, self.n_hidden, num_relations, num_bases=self.n_bases)
            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(self.n_hidden))

        # Node classification MLP
        self.mlp = nn.Sequential(
            Linear(n_hidden, 50), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(25, n_classes)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None, 
                batch: Optional[torch.Tensor] = None):
        """Forward pass for node classification"""
        # Extract edge type (assuming it's in the last column of edge attributes)
        if edge_attr is not None:
            edge_type = edge_attr[:, -1].long()
            edge_attr = self.edge_emb(edge_attr)
        else:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        
        x = self.node_emb(x)

        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.bns[i](self.convs[i](x, edge_index, edge_type)))) / 2
        
        return self.mlp(x)


class RGCNEdgeClassifier(BaseEdgeGNN):
    """
    Relational Graph Convolutional Network for Edge-level Money Laundering Detection
    Handles multiple edge types/relations
    """
    
    def __init__(self, num_features: int = 16, edge_dim: int = 19, n_classes: int = 2,
                 n_hidden: int = 100, num_gnn_layers: int = 3, num_relations: int = 8,
                 edge_update: bool = False, residual: bool = True,
                 dropout: float = 0.0, final_dropout: float = 0.5, n_bases: int = -1):
        super().__init__(num_features, edge_dim, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)

        self.num_features = num_features
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.residual = residual
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.n_classes = n_classes
        self.edge_update = edge_update
        self.num_relations = num_relations
        self.n_bases = n_bases if n_bases > 0 else num_relations

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.emlps = nn.ModuleList()

        if self.edge_update:
            self.emlps.append(nn.Sequential(
                nn.Linear(3 * self.n_hidden, self.n_hidden),
                nn.ReLU(),
                nn.Linear(self.n_hidden, self.n_hidden),
            ))
        
        for _ in range(self.num_gnn_layers):
            conv = RGCNConv(self.n_hidden, self.n_hidden, num_relations, num_bases=self.n_bases)
            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(self.n_hidden))

            if self.edge_update:
                self.emlps.append(nn.Sequential(
                    nn.Linear(3 * self.n_hidden, self.n_hidden),
                    nn.ReLU(),
                    nn.Linear(self.n_hidden, self.n_hidden),
                ))

        self.mlp = nn.Sequential(
            Linear(n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
            Linear(25, n_classes)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        """Forward pass for edge classification"""
        edge_type = edge_attr[:, -1].long()
        src, dst = edge_index

        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)

        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.bns[i](self.convs[i](x, edge_index, edge_type)))) / 2
            if self.edge_update:
                edge_attr = (edge_attr + F.relu(self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)))) / 2
        
        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        
        return self.mlp(x)


# =============================================================================
# PNA (Principal Neighbourhood Aggregation) Models
# =============================================================================

class PNANodeClassifier(BaseNodeGNN):
    """
    Principal Neighbourhood Aggregation for Node-level Money Laundering Detection
    """
    
    def __init__(self, num_features: int = 16, n_classes: int = 2, n_hidden: int = 100,
                 num_gnn_layers: int = 3, deg: Optional[torch.Tensor] = None,
                 dropout: float = 0.2, final_dropout: float = 0.5, edge_updates: bool = True):
        super().__init__(num_features, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        # Store edge_updates for compatibility (not used in node classifier)
        self.edge_updates = edge_updates
        
        # Ensure hidden dimension is divisible by 5 (PNA requirement)
        self.n_hidden = int((n_hidden // 5) * 5)
        
        # PNA specific aggregators and scalers
        self.aggregators = ['mean', 'min', 'max', 'std']
        self.scalers = ['identity', 'amplification', 'attenuation']
        
        # Handle degree tensor - create default if None
        if deg is None:
            print("Warning: No degree information provided for PNA, using default", flush=True)
            deg = torch.tensor([1.0] * 20, dtype=torch.float)
        self.deg = deg
        
        # Node embedding
        self.node_emb = Linear(num_features, self.n_hidden)
        
        # PNA layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_gnn_layers):
            conv = PNAConv(
                in_channels=self.n_hidden,
                out_channels=self.n_hidden,
                aggregators=self.aggregators,
                scalers=self.scalers,
                deg=self.deg,
                towers=5,
                pre_layers=1,
                post_layers=1,
                divide_input=False
            )
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(self.n_hidden))
        
        # Final classification layer
        self.classifier = nn.Sequential(
            Linear(self.n_hidden, self.n_hidden // 2),
            nn.ReLU(),
            Dropout(final_dropout),
            Linear(self.n_hidden // 2, self.n_hidden // 4),
            nn.ReLU(),
            Dropout(final_dropout),
            Linear(self.n_hidden // 4, n_classes)
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None, 
                batch: Optional[torch.Tensor] = None):
        """Forward pass for node classification"""
        # Node embedding
        x = self.node_emb(x)
        
        # PNA layers with residual connections
        for i in range(self.num_gnn_layers):
            x_new = self.convs[i](x, edge_index)
            x_new = F.relu(self.batch_norms[i](x_new))
            x = x + x_new if i > 0 else x_new
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        return self.classifier(x)


class PNAEdgeClassifier(BaseEdgeGNN):
    """
    Principal Neighbourhood Aggregation for Edge-level Money Laundering Detection
    """
    
    def __init__(self, num_features: int = 16, edge_dim: int = 19, n_classes: int = 2,
                 n_hidden: int = 100, num_gnn_layers: int = 3, deg: Optional[torch.Tensor] = None,
                 edge_updates: bool = True, dropout: float = 0.2, final_dropout: float = 0.5):
        super().__init__(num_features, edge_dim, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        # Ensure hidden dimension is divisible by 5
        self.n_hidden = int((n_hidden // 5) * 5)
        self.edge_updates = edge_updates
        
        # PNA specific aggregators and scalers (reduced for memory efficiency)
        if edge_updates:  # For edge classification, use fewer aggregators
            self.aggregators = ['mean', 'max']  # Reduced from 4 to 2
            self.scalers = ['identity', 'amplification']  # Reduced from 3 to 2
        else:  # For node classification, use full set
            self.aggregators = ['mean', 'min', 'max', 'std']
            self.scalers = ['identity', 'amplification', 'attenuation']
        
        # Handle degree tensor - create default if None
        if deg is None:
            print("Warning: No degree information provided for PNA Edge, using default", flush=True)
            deg = torch.tensor([1.0] * 20, dtype=torch.float)
        self.deg = deg
        
        # Embedding layers
        self.node_emb = Linear(num_features, self.n_hidden)
        self.edge_emb = Linear(edge_dim, self.n_hidden)
        
        # PNA layers
        self.convs = nn.ModuleList()
        self.emlps = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_gnn_layers):
            # Reduce towers for memory efficiency in edge classification
            towers = 3 if edge_updates else 5  # Use fewer towers for edge classification
            conv = PNAConv(
                in_channels=self.n_hidden,
                out_channels=self.n_hidden,
                aggregators=self.aggregators,
                scalers=self.scalers,
                deg=self.deg,
                towers=towers,
                pre_layers=1,
                post_layers=1,
                divide_input=False,
                edge_dim=self.n_hidden
            )
            
            if edge_updates:
                self.emlps.append(nn.Sequential(
                    Linear(3 * self.n_hidden, self.n_hidden),
                    nn.ReLU(),
                    Linear(self.n_hidden, self.n_hidden),
                ))
            
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(self.n_hidden))
        
        # Final classification layer
        self.classifier = nn.Sequential(
            Linear(self.n_hidden * 3, 128),
            nn.ReLU(),
            Dropout(final_dropout),
            Linear(128, 64),
            nn.ReLU(),
            Dropout(final_dropout),
            Linear(64, n_classes)
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        """Forward pass for edge classification"""
        src, dst = edge_index
        
        # Embedding
        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)
        
        # PNA layers
        for i in range(self.num_gnn_layers):
            x_new = self.convs[i](x, edge_index, edge_attr)
            x_new = F.relu(self.batch_norms[i](x_new))
            x = (x + x_new) / 2 if i > 0 else x_new
            
            if self.edge_updates:
                edge_attr_new = self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1))
                edge_attr = (edge_attr + edge_attr_new) / 2
        
        # Edge-level prediction
        edge_repr = x[edge_index.T].reshape(-1, 2 * self.n_hidden)
        edge_repr = F.relu(edge_repr)
        edge_repr = torch.cat([edge_repr, edge_attr], dim=1)
        
        return self.classifier(edge_repr)


# =============================================================================
# Hybrid Advanced Node Classifier
# =============================================================================

class HybridAdvancedNodeClassifier(BaseNodeGNN):
    """
    Advanced Hybrid GNN for Node-level Money Laundering Detection
    
    Integrates multiple GNN principles to reduce false positives:
    - GAT-style attention mechanism for transaction importance scoring
    - RGCN-style heterogeneous transformations per transaction type
    - Temporal feature integration in attention scoring
    - Residual connections for deep network stability
    - Layer normalization for training stabilization
    - Input feature projection MLP for optimal feature combination
    - Strategic dropout for regularization
    """
    
    def __init__(self, num_features: int = 16, n_classes: int = 2, n_hidden: int = 100,
                 num_gnn_layers: int = 3, n_heads: int = 4, num_relations: int = 8,
                 edge_dim: int = 19, dropout: float = 0.2, final_dropout: float = 0.5,
                 use_temporal_attention: bool = True, input_projection_layers: int = 2):
        super().__init__(num_features, n_classes, n_hidden, num_gnn_layers, dropout, final_dropout)
        
        # Ensure hidden dimension is divisible by number of heads
        tmp_out = n_hidden // n_heads
        self.n_hidden = tmp_out * n_heads
        self.n_heads = n_heads
        self.num_relations = num_relations
        self.edge_dim = edge_dim
        self.use_temporal_attention = use_temporal_attention
        
        # Input Feature Projection MLP (2-3 layers for optimal feature combination)
        projection_layers = []
        if input_projection_layers >= 1:
            projection_layers.extend([
                nn.Linear(num_features, self.n_hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        if input_projection_layers >= 2:
            projection_layers.extend([
                nn.Linear(self.n_hidden, self.n_hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        if input_projection_layers >= 3:
            projection_layers.extend([
                nn.Linear(self.n_hidden, self.n_hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        
        self.input_projection = nn.Sequential(*projection_layers)
        
        # Edge feature projection for temporal integration
        self.edge_projection = nn.Linear(edge_dim, self.n_hidden)
        
        # Heterogeneous/Relational transformation matrices (RGCN principle)
        self.relation_transformations = nn.ModuleList([
            nn.Linear(self.n_hidden, self.n_hidden) for _ in range(num_relations)
        ])
        
        # Attention mechanism components (GAT principle with temporal integration)
        self.attention_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for _ in range(num_gnn_layers):
            # Multi-head attention with temporal integration
            attention_layer = nn.ModuleDict({
                'W_query': nn.Linear(self.n_hidden, self.n_hidden),
                'W_key': nn.Linear(self.n_hidden, self.n_hidden),
                'W_value': nn.Linear(self.n_hidden, self.n_hidden),
                'W_temporal': nn.Linear(self.n_hidden, self.n_hidden) if use_temporal_attention else None,
                'attention_head': nn.MultiheadAttention(
                    embed_dim=self.n_hidden,
                    num_heads=n_heads,
                    dropout=dropout,
                    batch_first=True
                )
            })
            self.attention_layers.append(attention_layer)
            
            # Layer normalization for stabilization
            self.layer_norms.append(nn.LayerNorm(self.n_hidden))
        
        # Final classification head with dropout
        self.classifier = nn.Sequential(
            nn.Linear(self.n_hidden, self.n_hidden // 2),
            nn.ReLU(),
            nn.Dropout(final_dropout),
            nn.Linear(self.n_hidden // 2, self.n_hidden // 4),
            nn.ReLU(),
            nn.Dropout(final_dropout),
            nn.Linear(self.n_hidden // 4, n_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using Xavier/Glorot initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def _extract_edge_type(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """Extract edge type from edge attributes (assumes last column is edge type)"""
        if edge_attr is not None and edge_attr.size(1) > 0:
            return edge_attr[:, -1].long().clamp(0, self.num_relations - 1)
        else:
            return torch.zeros(edge_attr.size(0) if edge_attr is not None else 0, 
                             dtype=torch.long, device=edge_attr.device if edge_attr is not None else 'cpu')
    
    def _compute_temporal_attention_scores(self, node_features: torch.Tensor, 
                                         edge_features: torch.Tensor, 
                                         edge_index: torch.Tensor) -> torch.Tensor:
        """
        Compute attention scores with temporal feature integration
        
        Args:
            node_features: Node feature matrix [num_nodes, hidden_dim]
            edge_features: Edge feature matrix [num_edges, hidden_dim]
            edge_index: Edge connectivity [2, num_edges]
            
        Returns:
            attention_scores: Attention weights [num_edges]
        """
        src, dst = edge_index
        
        # Get source and destination node features
        src_features = node_features[src]  # [num_edges, hidden_dim]
        dst_features = node_features[dst]  # [num_edges, hidden_dim]
        
        # Combine node and temporal edge features for attention scoring
        if self.use_temporal_attention and edge_features is not None:
            # Temporal integration: combine source, destination, and temporal edge features
            combined_features = src_features + dst_features + edge_features
        else:
            combined_features = src_features + dst_features
        
        # Compute attention scores using a simple scoring function
        attention_scores = torch.sum(combined_features, dim=1)  # [num_edges]
        attention_scores = F.softmax(attention_scores, dim=0)
        
        return attention_scores
    
    def _apply_heterogeneous_transformation(self, node_features: torch.Tensor, 
                                          edge_index: torch.Tensor, 
                                          edge_types: torch.Tensor) -> torch.Tensor:
        """
        Apply heterogeneous/relational transformations based on edge types (RGCN principle)
        
        Args:
            node_features: Node features [num_nodes, hidden_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_types: Edge type for each edge [num_edges]
            
        Returns:
            transformed_features: Transformed node features [num_nodes, hidden_dim]
        """
        src, dst = edge_index
        num_nodes = node_features.size(0)
        
        # Initialize output features
        transformed_features = torch.zeros_like(node_features)
        
        # Apply relation-specific transformations
        for relation_id in range(self.num_relations):
            # Find edges of this relation type
            relation_mask = (edge_types == relation_id)
            
            if relation_mask.sum() > 0:
                # Get edges of this relation
                relation_edges = edge_index[:, relation_mask]
                relation_src, relation_dst = relation_edges
                
                # Apply relation-specific transformation
                relation_transform = self.relation_transformations[relation_id]
                
                # Aggregate messages from source nodes to destination nodes
                src_transformed = relation_transform(node_features[relation_src])
                
                # Use scatter_add to aggregate messages to destination nodes
                transformed_features.index_add_(0, relation_dst, src_transformed)
        
        # Add self-connections (identity transformation)
        self_transform = self.relation_transformations[0]  # Use first transformation for self-loops
        transformed_features += self_transform(node_features)
        
        return transformed_features
    
    def _message_passing_layer(self, x: torch.Tensor, edge_index: torch.Tensor, 
                              edge_attr: Optional[torch.Tensor], layer_idx: int) -> torch.Tensor:
        """
        Single message passing layer with all integrated principles
        
        Args:
            x: Node features [num_nodes, hidden_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim]
            layer_idx: Current layer index
            
        Returns:
            updated_x: Updated node features [num_nodes, hidden_dim]
        """
        residual = x  # Store for residual connection
        
        # 1. Project edge features for temporal integration
        if edge_attr is not None:
            projected_edge_features = self.edge_projection(edge_attr)
            edge_types = self._extract_edge_type(edge_attr)
        else:
            projected_edge_features = None
            edge_types = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)
        
        # 2. Apply heterogeneous/relational transformations (RGCN principle)
        x_transformed = self._apply_heterogeneous_transformation(x, edge_index, edge_types)
        
        # 3. Compute temporal attention scores (GAT principle with temporal integration)
        if projected_edge_features is not None:
            attention_scores = self._compute_temporal_attention_scores(
                x, projected_edge_features, edge_index
            )
        else:
            # Fallback to simple attention without temporal features
            src, dst = edge_index
            attention_scores = F.softmax(
                torch.sum(x[src] * x[dst], dim=1), dim=0
            )
        
        # 4. Apply attention-weighted message aggregation
        src, dst = edge_index
        
        # Weight the transformed features by attention scores
        weighted_messages = x_transformed[src] * attention_scores.unsqueeze(1)
        
        # Aggregate messages to destination nodes
        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, dst, weighted_messages)
        
        # 5. Apply residual connection
        x_with_residual = residual + aggregated
        
        # 6. Apply layer normalization for stabilization
        x_normalized = self.layer_norms[layer_idx](x_with_residual)
        
        # 7. Apply activation and dropout
        x_output = F.relu(x_normalized)
        x_output = F.dropout(x_output, p=self.dropout, training=self.training)
        
        return x_output
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None, 
                batch: Optional[torch.Tensor] = None):
        """Forward pass with integrated principles"""
        
        # Input validation
        if x is None:
            raise ValueError("Input node features (x) cannot be None")
        if edge_index is None:
            raise ValueError("Edge index cannot be None")
        
        # 1. Input Feature Projection MLP (optimal feature combination)
        x = self.input_projection(x)
        
        # 2. Multiple message passing layers with all integrated principles
        for layer_idx in range(self.num_gnn_layers):
            x = self._message_passing_layer(x, edge_index, edge_attr, layer_idx)
        
        # 3. Final classification with dropout
        output = self.classifier(x)
        
        return output


# =============================================================================
# Model Factory Functions
# =============================================================================

def create_model(model_type: str, task_type: str, **kwargs):
    """
    Factory function to create GNN models
    
    Args:
        model_type: One of ['GINE', 'GAT', 'RGCN', 'PNA']
        task_type: One of ['node', 'edge']
        **kwargs: Additional model parameters
    
    Returns:
        Initialized model
    """
    model_map = {
        ('GINE', 'node'): GINNodeClassifier,
        ('GINE', 'edge'): GINEdgeClassifier,
        ('GAT', 'node'): GATNodeClassifier,
        ('GAT', 'edge'): GATEdgeClassifier,
        ('RGCN', 'node'): RGCNNodeClassifier,
        ('RGCN', 'edge'): RGCNEdgeClassifier,
        ('PNA', 'node'): PNANodeClassifier,
        ('PNA', 'edge'): PNAEdgeClassifier,
        ('HYBRID', 'node'): HybridAdvancedNodeClassifier,  # New hybrid model
    }
    
    key = (model_type.upper(), task_type.lower())
    if key not in model_map:
        raise ValueError(f"Model combination not supported: {model_type} + {task_type}")
    
    # Ensure edge_dim is set correctly for edge models
    if task_type.lower() == 'edge':
        # If not provided, set edge_dim to 18 (your dataset's edge feature count)
        if 'edge_dim' not in kwargs or kwargs['edge_dim'] is None:
            kwargs['edge_dim'] = 18
    return model_map[key](**kwargs)


def get_model_info():
    """
    Returns information about available models and their configurations
    """
    info = {
        'models': ['GINE', 'GAT', 'RGCN', 'PNA', 'HYBRID'],
        'tasks': ['node', 'edge'],
        'default_configs': {
            'node_features': 16,  # Latent features from AutoEncoder
            'edge_features': 19,  # Timestamp, amount, edge_type + 16 latent features
            'hidden_dim': 100,
            'num_layers': 3,
            'num_classes': 2,
            'dropout': 0.2,
            'final_dropout': 0.5,
            'num_relations': 8,  # For RGCN and HYBRID
            'n_heads': 4,  # For GAT and HYBRID
            'use_temporal_attention': True,  # For HYBRID
            'input_projection_layers': 2,  # For HYBRID
        }
    }
    return info


# =============================================================================
# Usage Examples and Testing
# =============================================================================

if __name__ == "__main__":
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Print model information
    info = get_model_info()
    print("\nAvailable Models:")
    for model in info['models']:
        for task in info['tasks']:
            print(f"  - {model} ({task}-level classification)")
    
    # Example usage
    print("\nTesting model creation...")
    
    # Create sample data
    num_nodes = 100
    num_edges = 200
    node_features = torch.randn(num_nodes, 16)  # 16 latent features
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, 19)  # 19 edge features
    
    # Test each model type
    for model_type in ['GINE', 'GAT', 'RGCN', 'PNA', 'HYBRID']:
        print(f"\n--- Testing {model_type} ---")
        
        # Node-level model
        try:
            node_model = create_model(model_type, 'node')
            node_output = node_model(node_features, edge_index, edge_attr)
            print(f"✓ {model_type} Node Classifier: {node_output.shape}")
        except Exception as e:
            print(f"✗ {model_type} Node Classifier failed: {e}")
        
        # Edge-level model (skip for HYBRID as it's node-only)
        if model_type != 'HYBRID':
            try:
                edge_model = create_model(model_type, 'edge')
                edge_output = edge_model(node_features, edge_index, edge_attr)
                print(f"✓ {model_type} Edge Classifier: {edge_output.shape}")
            except Exception as e:
                print(f"✗ {model_type} Edge Classifier failed: {e}")
    
    print("\nModel creation test completed!")