#!/usr/bin/env python3
"""
Optuna Hyperparameter Optimization for GNN Models
Anti-Money Laundering Detection

This script performs hyperparameter optimization using Optuna across five GNN architectures:
GAT, RGCN, GINE, PNA, and HYBRID.

Primary optimization objectives:
- Maximize precision (reduce false positives)
- Minimize false positive rate (FPR)

The script reuses training logic from updated_training.py and supports both node and edge classification.
"""

import os
import sys
import json
import argparse
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from optuna.trial import Trial
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

# Import from existing training infrastructure
from updated_training import (
    GNNTrainer, MemoryEfficientDataLoader, GraphDataProcessor,
    MetricsCalculator, FocalLoss, EarlyStopping
)
from models import create_model

# Suppress warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)


class OptunaGNNOptimizer:
    """
    Optuna-based hyperparameter optimization for GNN models
    
    Optimizes for precision and low false positive rate (FPR) as primary metrics.
    Searches both general and architecture-specific hyperparameters.
    """
    
    def __init__(self, args):
        """
        Initialize optimizer with configuration
        
        Args:
            args: Namespace with optimization configuration
        """
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create output directories
        self.logs_dir = Path('optuna_logs')
        self.errors_dir = Path('optuna_errors')
        self.models_dir = Path('optuna_models')
        
        for dir_path in [self.logs_dir, self.errors_dir, self.models_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Study identifier
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.study_name = f"{args.model_type}_{args.classification_type}_{timestamp}"
        
        # Results tracking
        self.all_trials_results = []
        
        print(f"Initializing Optuna HPO for {args.model_type} ({args.classification_type} classification)")
        print(f"Device: {self.device}")
        print(f"Study name: {self.study_name}")
        print(f"Number of trials: {args.n_trials}")
        print(f"Primary objectives: Maximize Precision, Minimize FPR")
    
    def suggest_general_hyperparameters(self, trial: Trial) -> Dict:
        """
        Suggest general hyperparameters common to all architectures
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Dictionary of suggested hyperparameters
        """
        params = {
            # Data configuration
            'autoencoder_type': trial.suggest_categorical('autoencoder_type', ['ae', 'vae']),
            'latent_dim': trial.suggest_categorical('latent_dim', [16, 32, 48, 64]),
            
            # Learning configuration
            'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
            'hidden_dim': trial.suggest_categorical('hidden_dim', [64, 100, 128, 192, 256]),  # Reduced from 512
            'num_gnn_layers': trial.suggest_int('num_gnn_layers', 2, 4),  # Reduced from 5
            'dropout': trial.suggest_float('dropout', 0.0, 0.5),  # Reduced from 0.6
            'final_dropout': trial.suggest_float('final_dropout', 0.3, 0.6),  # Reduced from 0.7
            
            # Training configuration
            'epochs': trial.suggest_categorical('epochs', [50, 75, 100, 150, 200]),
            
            # Batch size (classification-type dependent)
            'batch_size': self._suggest_batch_size(trial),
            
            # Loss function
            'loss_type': trial.suggest_categorical('loss_type', ['focal', 'weighted_ce', 'ce']),
        }
        
        # Focal loss specific parameters
        if params['loss_type'] == 'focal':
            params['focal_alpha'] = trial.suggest_float('focal_alpha', 0.1, 0.5)
            params['focal_gamma'] = trial.suggest_float('focal_gamma', 1.0, 5.0)
            
        return params
    
    def _suggest_batch_size(self, trial: Trial) -> int:
        """Suggest appropriate batch size based on classification type"""
        if self.args.classification_type == 'node':
            # Based on successful training: max observed is 1024
            return trial.suggest_categorical('batch_size', [128, 256, 500, 512])
        else:  # edge classification
            # Based on successful training: max observed is 8192 for edge
            return trial.suggest_categorical('batch_size', [128, 256, 512, 1024, 2048])
    
    def suggest_architecture_hyperparameters(self, trial: Trial, model_type: str) -> Dict:
        """
        Suggest architecture-specific hyperparameters
        
        Args:
            trial: Optuna trial object
            model_type: GNN architecture type
            
        Returns:
            Dictionary of architecture-specific hyperparameters
        """
        params = {}
        
        if model_type == 'GAT':
            params.update({
                'gat_heads': trial.suggest_categorical('gat_heads', [2, 4, 6, 8, 10, 12, 16]),  # Max 16 observed
                'gat_edge_updates': trial.suggest_categorical('gat_edge_updates', [True, False]),
            })
        
        elif model_type == 'RGCN':
            params.update({
                'rgcn_num_relations': trial.suggest_categorical('rgcn_num_relations', [4, 8, 12, 16, 20]),  # Max 20 observed
                'rgcn_num_bases': trial.suggest_int('rgcn_num_bases', 2, 8),  # Max 8 observed
                'rgcn_edge_updates': trial.suggest_categorical('rgcn_edge_updates', [True, False]),
            })
        
        elif model_type == 'GINE':
            params.update({
                'gine_edge_updates': trial.suggest_categorical('gine_edge_updates', [True, False]),
            })
        
        elif model_type == 'PNA':
            # PNA aggregators and scalers
            aggregators_options = [
                'mean,min,max,std',
                'mean,max,std',
                'mean,min,max',
                'sum,mean,max,std'
            ]
            scalers_options = [
                'identity,amplification,attenuation',
                'identity,amplification',
                'amplification,attenuation',
                'identity'
            ]
            
            params.update({
                'pna_aggregators': trial.suggest_categorical('pna_aggregators', aggregators_options),
                'pna_scalers': trial.suggest_categorical('pna_scalers', scalers_options),
                'pna_edge_updates': trial.suggest_categorical('pna_edge_updates', [True, False]),
            })
        
        elif model_type == 'HYBRID':
            # HYBRID only supports node classification
            if self.args.classification_type != 'node':
                raise ValueError("HYBRID model only supports node classification")
            
            params.update({
                'hybrid_heads': trial.suggest_categorical('hybrid_heads', [2, 4, 6, 8]),  # Max 8 observed
                'hybrid_num_relations': trial.suggest_categorical('hybrid_num_relations', [4, 8, 10, 16]),  # Max 16 observed
                'hybrid_temporal_attention': trial.suggest_categorical('hybrid_temporal_attention', [True, False]),
                'hybrid_projection_layers': trial.suggest_categorical('hybrid_projection_layers', [1, 2, 3]),
            })
        
        return params
    
    def create_args_namespace(self, trial: Trial) -> argparse.Namespace:
        """
        Create argument namespace for training with trial hyperparameters
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Namespace with all hyperparameters for training
        """
        # Get general hyperparameters
        general_params = self.suggest_general_hyperparameters(trial)
        
        # Get architecture-specific hyperparameters
        arch_params = self.suggest_architecture_hyperparameters(trial, self.args.model_type)
        
        # Create namespace with base configuration
        train_args = argparse.Namespace(
            # Fixed parameters from command line
            model_type=self.args.model_type,
            classification_type=self.args.classification_type,
            
            # For compatibility
            cv_folds=5,
            data_split_strategy='temporal',
            
            # General hyperparameters from trial (including data config)
            autoencoder_type=general_params['autoencoder_type'],
            latent_dim=general_params['latent_dim'],
            learning_rate=general_params['learning_rate'],
            hidden_dim=general_params['hidden_dim'],
            epochs=general_params['epochs'],
            dropout=general_params['dropout'],
            final_dropout=general_params['final_dropout'],
            num_gnn_layers=general_params['num_gnn_layers'],
            loss_type=general_params['loss_type'],
        )
        
        # Add focal loss parameters if applicable
        if general_params['loss_type'] == 'focal':
            train_args.focal_alpha = general_params['focal_alpha']
            train_args.focal_gamma = general_params['focal_gamma']
        
        # Add batch size parameters
        if self.args.classification_type == 'node':
            train_args.node_batch_size = general_params['batch_size']
            train_args.edge_batch_size = None
        else:
            train_args.edge_batch_size = general_params['batch_size']
            train_args.node_batch_size = None
        
        # Add architecture-specific parameters with defaults for all types
        # GAT parameters
        train_args.gat_heads = arch_params.get('gat_heads', 4)
        train_args.gat_edge_updates = arch_params.get('gat_edge_updates', True)
        
        # RGCN parameters
        train_args.rgcn_num_relations = arch_params.get('rgcn_num_relations', 8)
        train_args.rgcn_num_bases = arch_params.get('rgcn_num_bases', 4)
        train_args.rgcn_edge_updates = arch_params.get('rgcn_edge_updates', True)
        
        # GINE parameters
        train_args.gine_edge_updates = arch_params.get('gine_edge_updates', False)
        
        # PNA parameters
        train_args.pna_aggregators = arch_params.get('pna_aggregators', 'mean,min,max,std')
        train_args.pna_scalers = arch_params.get('pna_scalers', 'identity,amplification,attenuation')
        train_args.pna_edge_updates = arch_params.get('pna_edge_updates', True)
        
        # HYBRID parameters
        train_args.hybrid_heads = arch_params.get('hybrid_heads', 4)
        train_args.hybrid_num_relations = arch_params.get('hybrid_num_relations', 8)
        train_args.hybrid_temporal_attention = arch_params.get('hybrid_temporal_attention', True)
        train_args.hybrid_projection_layers = arch_params.get('hybrid_projection_layers', 2)
        
        return train_args
    
    def objective(self, trial: Trial) -> Tuple[float, float]:
        """
        Optuna objective function - multi-objective optimization
        
        Primary objectives:
        1. Maximize precision (minimize false positives)
        2. Minimize false positive rate (FPR)
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Tuple of (precision, FPR) for multi-objective optimization
        """
        try:
            # Create training arguments with trial hyperparameters
            train_args = self.create_args_namespace(trial)
            
            print(f"\nTrial {trial.number}: Testing hyperparameters...")
            print(f"  Learning Rate: {train_args.learning_rate:.6f}")
            print(f"  Hidden Dim: {train_args.hidden_dim}")
            print(f"  Epochs: {train_args.epochs}")
            print(f"  Dropout: {train_args.dropout:.3f}")
            print(f"  Loss: {train_args.loss_type}")
            
            # Log architecture-specific parameters
            if self.args.model_type == 'GAT':
                print(f"  GAT Heads: {train_args.gat_heads}, Edge Updates: {train_args.gat_edge_updates}")
            elif self.args.model_type == 'RGCN':
                print(f"  RGCN Relations: {train_args.rgcn_num_relations}, Bases: {train_args.rgcn_num_bases}")
            elif self.args.model_type == 'GINE':
                print(f"  GINE Edge Updates: {train_args.gine_edge_updates}")
            elif self.args.model_type == 'PNA':
                print(f"  PNA Aggregators: {train_args.pna_aggregators}")
                print(f"  PNA Scalers: {train_args.pna_scalers}")
            elif self.args.model_type == 'HYBRID':
                print(f"  HYBRID Heads: {train_args.hybrid_heads}, Relations: {train_args.hybrid_num_relations}")
                print(f"  Temporal Attention: {train_args.hybrid_temporal_attention}")
            
            # Initialize trainer
            trainer = GNNTrainer(train_args)
            
            # Setup data loading
            trainer.setup_data_loading()
            
            # Create model
            trainer.create_model()
            
            # Train model
            history = trainer.train()
            
            # Evaluate on validation set to get metrics
            criterion = trainer.create_loss_function()
            val_metrics = trainer.evaluate('val', criterion)
            
            # Extract primary metrics
            precision = val_metrics.get('precision', 0.0)
            fpr = val_metrics.get('fpr', 1.0)  # False positive rate
            
            # Additional metrics for reporting
            recall = val_metrics.get('recall', 0.0)
            f1 = val_metrics.get('f1', 0.0)
            pr_auc = val_metrics.get('pr_auc', 0.0)
            
            print(f"\nTrial {trial.number} Results:")
            print(f"  Precision: {precision:.4f}")
            print(f"  FPR: {fpr:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1: {f1:.4f}")
            print(f"  PR-AUC: {pr_auc:.4f}")
            
            # Save trial results
            trial_result = {
                'trial_number': trial.number,
                'model_type': self.args.model_type,
                'classification_type': self.args.classification_type,
                'precision': precision,
                'fpr': fpr,
                'recall': recall,
                'f1': f1,
                'pr_auc': pr_auc,
                'autoencoder_type': train_args.autoencoder_type,
                'latent_dim': train_args.latent_dim,
                'learning_rate': train_args.learning_rate,
                'hidden_dim': train_args.hidden_dim,
                'epochs': train_args.epochs,
                'dropout': train_args.dropout,
                'loss_type': train_args.loss_type,
            }
            
            # Add architecture-specific parameters to results
            if self.args.model_type == 'GAT':
                trial_result.update({
                    'gat_heads': train_args.gat_heads,
                    'gat_edge_updates': train_args.gat_edge_updates,
                })
            elif self.args.model_type == 'RGCN':
                trial_result.update({
                    'rgcn_num_relations': train_args.rgcn_num_relations,
                    'rgcn_num_bases': train_args.rgcn_num_bases,
                    'rgcn_edge_updates': train_args.rgcn_edge_updates,
                })
            elif self.args.model_type == 'GINE':
                trial_result.update({
                    'gine_edge_updates': train_args.gine_edge_updates,
                })
            elif self.args.model_type == 'PNA':
                trial_result.update({
                    'pna_aggregators': train_args.pna_aggregators,
                    'pna_scalers': train_args.pna_scalers,
                    'pna_edge_updates': train_args.pna_edge_updates,
                })
            elif self.args.model_type == 'HYBRID':
                trial_result.update({
                    'hybrid_heads': train_args.hybrid_heads,
                    'hybrid_num_relations': train_args.hybrid_num_relations,
                    'hybrid_temporal_attention': train_args.hybrid_temporal_attention,
                    'hybrid_projection_layers': train_args.hybrid_projection_layers,
                })
            
            self.all_trials_results.append(trial_result)
            
            # Save model if it's among the best
            if precision > 0.5 and fpr < 0.3:  # Basic threshold for saving
                model_path = self.models_dir / f"trial_{trial.number}_model.pt"
                torch.save({
                    'trial_number': trial.number,
                    'model_state_dict': trainer.model.state_dict(),
                    'hyperparameters': trial_result,
                    'metrics': val_metrics,
                }, model_path)
                print(f"  Model saved: {model_path}")
            
            # Return negative FPR for minimization (Optuna maximizes by default in multi-objective)
            # We return precision (to maximize) and negative FPR (so maximizing it minimizes FPR)
            return precision, -fpr
        
        except Exception as e:
            print(f"Trial {trial.number} failed with error: {str(e)}")
            
            # Log error
            error_log_path = self.errors_dir / f"trial_{trial.number}_error.txt"
            with open(error_log_path, 'w') as f:
                f.write(f"Trial {trial.number} Error\n")
                f.write(f"Timestamp: {datetime.now()}\n")
                f.write(f"Error: {str(e)}\n")
                f.write(f"Trial params: {trial.params}\n")
            
            # Return worst possible values
            return 0.0, -1.0
    
    def optimize(self):
        """
        Run Optuna optimization study
        
        Uses multi-objective optimization with TPE sampler and median pruner.
        """
        print("\n" + "="*80)
        print("Starting Optuna Hyperparameter Optimization")
        print("="*80)
        
        # Create Optuna study with multi-objective optimization
        study = optuna.create_study(
            study_name=self.study_name,
            directions=['maximize', 'maximize'],  # Maximize precision, maximize -FPR (i.e., minimize FPR)
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        )
        
        # Run optimization
        study.optimize(
            self.objective,
            n_trials=self.args.n_trials,
            show_progress_bar=True,
        )
        
        print("\n" + "="*80)
        print("Optimization Complete")
        print("="*80)
        
        # Save all trials results
        self.save_all_trials_results()
        
        # Analyze and save best trials
        self.analyze_best_trials(study)
        
        return study
    
    def save_all_trials_results(self):
        """Save all trials results to CSV"""
        if not self.all_trials_results:
            print("No trial results to save.")
            return
        
        results_df = pd.DataFrame(self.all_trials_results)
        
        # Sort by precision (descending) and FPR (ascending)
        results_df = results_df.sort_values(['precision', 'fpr'], ascending=[False, True])
        
        # Save to CSV
        csv_path = self.logs_dir / f"{self.study_name}_all_trials.csv"
        results_df.to_csv(csv_path, index=False)
        
        print(f"\nAll trials results saved to: {csv_path}")
        print(f"Total trials completed: {len(results_df)}")
    
    def analyze_best_trials(self, study: optuna.Study):
        """
        Analyze and report best trials from multi-objective optimization
        
        Args:
            study: Completed Optuna study
        """
        print("\n" + "="*80)
        print("Best Trials Analysis")
        print("="*80)
        
        # Get Pareto front trials (non-dominated solutions)
        try:
            pareto_trials = study.best_trials
            
            print(f"\nNumber of Pareto optimal trials: {len(pareto_trials)}")
            
            # Save Pareto front trials
            pareto_data = []
            for i, trial in enumerate(pareto_trials):
                precision, neg_fpr = trial.values
                fpr = -neg_fpr
                
                trial_info = {
                    'pareto_rank': i + 1,
                    'trial_number': trial.number,
                    'precision': precision,
                    'fpr': fpr,
                }
                trial_info.update(trial.params)
                pareto_data.append(trial_info)
                
                print(f"\nPareto Trial {i+1} (Trial #{trial.number}):")
                print(f"  Precision: {precision:.4f}")
                print(f"  FPR: {fpr:.4f}")
            
            # Save Pareto front to CSV
            pareto_df = pd.DataFrame(pareto_data)
            pareto_csv_path = self.logs_dir / f"{self.study_name}_pareto_front.csv"
            pareto_df.to_csv(pareto_csv_path, index=False)
            print(f"\nPareto front saved to: {pareto_csv_path}")
            
            # Find best trial for precision
            best_precision_trial = max(pareto_trials, key=lambda t: t.values[0])
            precision, neg_fpr = best_precision_trial.values
            
            print("\n" + "-"*80)
            print("Best Trial for Precision:")
            print("-"*80)
            print(f"Trial Number: {best_precision_trial.number}")
            print(f"Precision: {precision:.4f}")
            print(f"FPR: {-neg_fpr:.4f}")
            print("\nHyperparameters:")
            for key, value in best_precision_trial.params.items():
                print(f"  {key}: {value}")
            
            # Save best hyperparameters to JSON
            best_params_path = self.logs_dir / f"{self.study_name}_best_hyperparameters.json"
            with open(best_params_path, 'w') as f:
                json.dump({
                    'trial_number': best_precision_trial.number,
                    'precision': precision,
                    'fpr': -neg_fpr,
                    'hyperparameters': best_precision_trial.params,
                }, f, indent=2)
            
            print(f"\nBest hyperparameters saved to: {best_params_path}")
            
        except Exception as e:
            print(f"Error analyzing best trials: {str(e)}")
    
    def create_optimization_report(self, study: optuna.Study):
        """
        Create comprehensive optimization report
        
        Args:
            study: Completed Optuna study
        """
        report_path = self.logs_dir / f"{self.study_name}_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("Optuna Hyperparameter Optimization Report\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Study Name: {self.study_name}\n")
            f.write(f"Model Type: {self.args.model_type}\n")
            f.write(f"Classification Type: {self.args.classification_type}\n")
            f.write(f"Total Trials: {len(study.trials)}\n")
            f.write(f"Timestamp: {datetime.now()}\n\n")
            
            f.write("Optimization Objectives:\n")
            f.write("  1. Maximize Precision (reduce false positives)\n")
            f.write("  2. Minimize False Positive Rate (FPR)\n\n")
            
            if study.best_trials:
                f.write(f"Pareto Optimal Solutions: {len(study.best_trials)}\n\n")
                
                for i, trial in enumerate(study.best_trials[:5]):  # Top 5
                    precision, neg_fpr = trial.values
                    f.write(f"Pareto Solution {i+1} (Trial #{trial.number}):\n")
                    f.write(f"  Precision: {precision:.4f}\n")
                    f.write(f"  FPR: {-neg_fpr:.4f}\n")
                    f.write(f"  Hyperparameters:\n")
                    for key, value in trial.params.items():
                        f.write(f"    {key}: {value}\n")
                    f.write("\n")
        
        print(f"\nOptimization report saved to: {report_path}")
    
    def train_best_model(self, study: optuna.Study):
        """
        Train the final model using the best hyperparameters found
        
        Args:
            study: Completed Optuna study
            
        Returns:
            Path to saved model checkpoint
        """
        print("\n" + "="*80)
        print("Training Final Model with Best Hyperparameters")
        print("="*80)
        
        try:
            # Get best trial (highest precision)
            if not study.best_trials:
                print("Error: No best trials found. Cannot train final model.")
                return None
            
            best_trial = max(study.best_trials, key=lambda t: t.values[0])
            precision, neg_fpr = best_trial.values
            fpr = -neg_fpr
            
            print(f"\nBest Trial Information:")
            print(f"  Trial Number: {best_trial.number}")
            print(f"  Precision: {precision:.4f}")
            print(f"  FPR: {fpr:.4f}")
            
            print(f"\nBest Hyperparameters:")
            for key, value in best_trial.params.items():
                print(f"  {key}: {value}")
            
            # Create a mock trial object to reuse create_args_namespace
            class MockTrial:
                def __init__(self, params):
                    self.params = params
                
                def suggest_categorical(self, name, choices):
                    return self.params.get(name, choices[0])
                
                def suggest_float(self, name, low, high, log=False):
                    return self.params.get(name, (low + high) / 2)
                
                def suggest_int(self, name, low, high):
                    return self.params.get(name, (low + high) // 2)
            
            mock_trial = MockTrial(best_trial.params)
            
            # Create training arguments with best hyperparameters
            train_args = self.create_args_namespace(mock_trial)
            
            print("\n" + "-"*80)
            print("Training Best Model...")
            print("-"*80)
            
            # Initialize trainer
            trainer = GNNTrainer(train_args)
            
            # Setup data loading
            print("Setting up data loading...")
            trainer.setup_data_loading()
            
            # Create model
            print("Creating model...")
            trainer.create_model()
            
            # Train model
            print("Starting training...")
            history = trainer.train()
            
            # Evaluate on validation and test sets
            criterion = trainer.create_loss_function()
            
            print("\nEvaluating on validation set...")
            val_metrics = trainer.evaluate('val', criterion)
            
            print("\nEvaluating on test set...")
            test_metrics = trainer.evaluate('test', criterion)
            
            # Print results
            print("\n" + "="*80)
            print("Final Model Performance")
            print("="*80)
            
            print("\nValidation Set:")
            for metric, value in val_metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {metric}: {value:.4f}")
            
            print("\nTest Set:")
            for metric, value in test_metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {metric}: {value:.4f}")
            
            # Save the best model
            model_filename = f"{self.study_name}_best_model.pt"
            model_path = self.models_dir / model_filename
            
            torch.save({
                'model_state_dict': trainer.model.state_dict(),
                'hyperparameters': best_trial.params,
                'trial_number': best_trial.number,
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
                'training_history': history,
                'model_type': self.args.model_type,
                'classification_type': self.args.classification_type,
            }, model_path)
            
            print("\n" + "-"*80)
            print(f"Best model saved to: {model_path}")
            print("-"*80)
            
            # Save metrics to JSON
            metrics_path = self.logs_dir / f"{self.study_name}_best_model_metrics.json"
            with open(metrics_path, 'w') as f:
                json.dump({
                    'trial_number': best_trial.number,
                    'hyperparameters': best_trial.params,
                    'validation_metrics': {k: float(v) if isinstance(v, (int, float)) else str(v) 
                                          for k, v in val_metrics.items()},
                    'test_metrics': {k: float(v) if isinstance(v, (int, float)) else str(v) 
                                    for k, v in test_metrics.items()},
                    'model_path': str(model_path),
                }, f, indent=2)
            
            print(f"Metrics saved to: {metrics_path}")
            
            return model_path
            
        except Exception as e:
            print(f"\nError training best model: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Optuna Hyperparameter Optimization for GNN Anti-Money Laundering Detection'
    )
    
    # Required arguments
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['GAT', 'RGCN', 'GINE', 'PNA', 'HYBRID'],
                       help='Type of GNN model to optimize')
    parser.add_argument('--classification_type', type=str, required=True,
                       choices=['edge', 'node'],
                       help='Classification task type')
    
    # Optimization configuration
    parser.add_argument('--n_trials', type=int, default=50,
                       help='Number of Optuna trials to run')
    
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_arguments()
    
    print("\n" + "="*80)
    print("Optuna Hyperparameter Optimization for GNN Models")
    print("Anti-Money Laundering Detection")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {args.model_type}")
    print(f"  Task: {args.classification_type} classification")
    print(f"  Trials: {args.n_trials}")
    print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"\nNote: Autoencoder type and latent dimension will be optimized as hyperparameters")
    
    # Validate configuration
    if args.model_type == 'HYBRID' and args.classification_type != 'node':
        print("\nError: HYBRID model only supports node classification.")
        return 1
    
    try:
        # Initialize optimizer
        optimizer = OptunaGNNOptimizer(args)
        
        # Run optimization
        study = optimizer.optimize()
        
        # Create comprehensive report
        optimizer.create_optimization_report(study)
        
        # Train final model with best hyperparameters
        print("\n" + "="*80)
        print("PHASE 2: Training Final Model with Best Hyperparameters")
        print("="*80)
        
        best_model_path = optimizer.train_best_model(study)
        
        if best_model_path:
            print("\n" + "="*80)
            print("Optimization and Final Training Completed Successfully!")
            print("="*80)
            print(f"\nResults saved in:")
            print(f"  - Logs: {optimizer.logs_dir}")
            print(f"  - Best Model: {best_model_path}")
            print(f"  - All Models: {optimizer.models_dir}")
            print(f"  - Errors: {optimizer.errors_dir}")
        else:
            print("\n" + "="*80)
            print("Optimization completed, but final model training failed")
            print("="*80)
            print(f"\nOptimization results saved in:")
            print(f"  - Logs: {optimizer.logs_dir}")
            print(f"  - Errors: {optimizer.errors_dir}")
        
        return 0
    
    except Exception as e:
        print(f"\nOptimization failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
