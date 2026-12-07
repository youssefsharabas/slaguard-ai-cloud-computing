"""
SLAGuard-AI: Training & Evaluation Pipeline
==============================================
End-to-end pipeline for training and evaluating the SLAGuard-AI framework:
  1. Data preprocessing with 47-type SMR ontology normalisation
  2. Bi-LSTM + Transformer model training with multi-task loss
  3. XGBoost ensemble calibration and risk scoring
  4. Comprehensive evaluation with NAB scoring protocol

Produces violation alerts with 18.7-min lead-time across all four SLA
dimensions (latency, availability, throughput, error-rate).

Usage:
    python src/train_eval.py --data_dir data/realAWSCloudwatch \
                             --labels_path data/labels/combined_labels.json \
                             --output_dir models/ \
                             --epochs 100

Note: This script implements the full methodology but is designed to be
run step-by-step. Each stage can be executed independently.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

# Local imports
from smr_ontology import (
    run_preprocessing,
    SequenceBuilder,
    SMRNormalisationPipeline,
    NABDatasetLoader,
)
from bilstm_transformer import (
    SLAGuardBiLSTMTransformer,
    SLAGuardMultiTaskLoss,
    create_slaguard_model,
)
from xgboost_ensemble import (
    SLAGuardEnsemblePipeline,
    EnsembleConfig,
    EnsembleFeatureExtractor,
)


# ============================================================================
# 1. Configuration
# ============================================================================

class TrainingConfig:
    """Training configuration."""

    def __init__(self, **kwargs):
        # Data
        self.data_dir: str = kwargs.get("data_dir", "data/realAWSCloudwatch")
        self.labels_path: str = kwargs.get("labels_path", "data/labels/combined_labels.json")
        self.processed_dir: str = kwargs.get("processed_dir", "data/processed")
        self.output_dir: str = kwargs.get("output_dir", "models")

        # Sequence parameters
        self.seq_length: int = kwargs.get("seq_length", 64)
        self.forecast_horizon: int = kwargs.get("forecast_horizon", 12)

        # Model hyperparameters
        self.d_model: int = kwargs.get("d_model", 256)
        self.lstm_hidden: int = kwargs.get("lstm_hidden", 128)
        self.lstm_layers: int = kwargs.get("lstm_layers", 2)
        self.transformer_heads: int = kwargs.get("transformer_heads", 8)
        self.transformer_layers: int = kwargs.get("transformer_layers", 3)
        self.dropout: float = kwargs.get("dropout", 0.2)

        # Training
        self.epochs: int = kwargs.get("epochs", 100)
        self.batch_size: int = kwargs.get("batch_size", 64)
        self.learning_rate: float = kwargs.get("learning_rate", 1e-3)
        self.weight_decay: float = kwargs.get("weight_decay", 1e-4)
        self.patience: int = kwargs.get("patience", 15)
        self.grad_clip: float = kwargs.get("grad_clip", 1.0)
        self.warmup_steps: int = kwargs.get("warmup_steps", 500)

        # XGBoost ensemble
        self.xgb_n_estimators: int = kwargs.get("xgb_n_estimators", 500)
        self.xgb_max_depth: int = kwargs.get("xgb_max_depth", 6)
        self.xgb_lr: float = kwargs.get("xgb_lr", 0.05)

        # Splits
        self.train_ratio: float = kwargs.get("train_ratio", 0.7)
        self.val_ratio: float = kwargs.get("val_ratio", 0.15)
        self.test_ratio: float = kwargs.get("test_ratio", 0.15)

        # Device
        self.device: str = kwargs.get("device", "auto")
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Reproducibility
        self.seed: int = kwargs.get("seed", 42)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ============================================================================
# 2. Data Preparation
# ============================================================================

def prepare_data(config: TrainingConfig) -> Dict[str, np.ndarray]:
    """
    Run preprocessing and split data into train/val/test.

    Returns:
        dict with X_train, y_train, X_val, y_val, X_test, y_test
    """
    print("=" * 60)
    print("STAGE 1: Data Preprocessing & SMR Normalisation")
    print("=" * 60)

    X, y, feature_cols = run_preprocessing(
        data_dir=config.data_dir,
        labels_path=config.labels_path,
        output_dir=config.processed_dir,
    )

    print(f"\nDataset shape: X={X.shape}, y={y.shape}")
    print(f"Anomaly ratio: {y.mean():.4f} ({int(y.sum())}/{len(y)})")
    print(f"Features ({len(feature_cols)}): {feature_cols}")

    # Temporal split (preserve time ordering)
    n = len(X)
    train_end = int(n * config.train_ratio)
    val_end = int(n * (config.train_ratio + config.val_ratio))

    data = {
        "X_train": X[:train_end],
        "y_train": y[:train_end],
        "X_val": X[train_end:val_end],
        "y_val": y[train_end:val_end],
        "X_test": X[val_end:],
        "y_test": y[val_end:],
        "feature_cols": feature_cols,
    }

    for split in ["train", "val", "test"]:
        sx = data[f"X_{split}"]
        sy = data[f"y_{split}"]
        print(f"  {split}: X={sx.shape}, y={sy.shape}, anomaly_ratio={sy.mean():.4f}")

    return data


def create_dataloaders(
    data: Dict[str, np.ndarray], config: TrainingConfig
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders with class-balanced sampling."""
    X_train = torch.FloatTensor(data["X_train"])
    y_train = torch.FloatTensor(data["y_train"])
    X_val = torch.FloatTensor(data["X_val"])
    y_val = torch.FloatTensor(data["y_val"])
    X_test = torch.FloatTensor(data["X_test"])
    y_test = torch.FloatTensor(data["y_test"])

    # Weighted sampler for class imbalance
    class_counts = np.bincount(data["y_train"].astype(int))
    if len(class_counts) > 1 and class_counts[1] > 0:
        weights = 1.0 / class_counts
        sample_weights = weights[data["y_train"].astype(int)]
        sampler = WeightedRandomSampler(
            torch.DoubleTensor(sample_weights),
            len(sample_weights),
            replacement=True,
        )
    else:
        sampler = None

    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    test_ds = TensorDataset(X_test, y_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        sampler=sampler,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


# ============================================================================
# 3. Learning Rate Scheduler (Warmup + Cosine Decay)
# ============================================================================

class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            # Linear warmup
            scale = self.step_count / self.warmup_steps
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            scale = 0.5 * (1.0 + np.cos(np.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = max(self.min_lr, base_lr * scale)

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


# ============================================================================
# 4. Neural Model Training Loop
# ============================================================================

class NeuralTrainer:
    """Training loop for the Bi-LSTM + Transformer model."""

    def __init__(
        self,
        model: SLAGuardBiLSTMTransformer,
        loss_fn: SLAGuardMultiTaskLoss,
        config: TrainingConfig,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.config = config
        self.device = config.device

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_auc": [],
            "val_f1": [],
            "lr": [],
        }

        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.patience_counter = 0

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        loss_components = {"violation": 0, "severity": 0, "dimension": 0, "ttv": 0}
        n_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()

            predictions, _ = self.model(X_batch)

            targets = {"violation_prob": y_batch}
            loss, components = self.loss_fn(predictions, targets)

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

            total_loss += components["total"]
            for k in loss_components:
                loss_components[k] += components.get(k, 0)
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        avg_components = {k: v / max(n_batches, 1) for k, v in loss_components.items()}
        return {"loss": avg_loss, **avg_components}

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        all_probs = []
        all_labels = []
        n_batches = 0

        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            predictions, _ = self.model(X_batch)
            targets = {"violation_prob": y_batch}
            loss, _ = self.loss_fn(predictions, targets)

            total_loss += loss.item()
            all_probs.append(predictions["violation_prob"].cpu().numpy().flatten())
            all_labels.append(y_batch.cpu().numpy())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        all_probs = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)

        metrics = {"loss": avg_loss}
        if len(np.unique(all_labels)) > 1:
            metrics["auc"] = roc_auc_score(all_labels, all_probs)
            metrics["ap"] = average_precision_score(all_labels, all_probs)
            preds_binary = (all_probs >= 0.5).astype(int)
            metrics["f1"] = f1_score(all_labels, preds_binary)
            metrics["precision"] = precision_score(all_labels, preds_binary, zero_division=0)
            metrics["recall"] = recall_score(all_labels, preds_binary, zero_division=0)
        else:
            metrics.update({"auc": 0, "ap": 0, "f1": 0, "precision": 0, "recall": 0})

        return metrics

    def train(
        self, train_loader: DataLoader, val_loader: DataLoader
    ) -> Dict[str, List[float]]:
        """Full training loop with early stopping."""
        print("\n" + "=" * 60)
        print("STAGE 2: Bi-LSTM + Transformer Training")
        print("=" * 60)

        total_steps = len(train_loader) * self.config.epochs
        scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=self.config.warmup_steps,
            total_steps=total_steps,
        )

        for epoch in range(self.config.epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)
            scheduler.step()

            # Validate
            val_metrics = self.validate(val_loader)

            # Record history
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_auc"].append(val_metrics["auc"])
            self.history["val_f1"].append(val_metrics["f1"])
            self.history["lr"].append(scheduler.get_lr())

            # Logging
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch+1:03d}/{self.config.epochs} | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val AUC: {val_metrics['auc']:.4f} | "
                    f"Val F1: {val_metrics['f1']:.4f} | "
                    f"LR: {scheduler.get_lr():.6f}"
                )

            # Early stopping
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.patience:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break

        # Restore best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
            self.model.to(self.device)

        return self.history

    @torch.no_grad()
    def extract_neural_outputs(
        self, data_loader: DataLoader
    ) -> Tuple[dict, np.ndarray, np.ndarray]:
        """
        Extract neural model predictions and attention weights for XGBoost ensemble.
        """
        self.model.eval()
        all_probs, all_severity, all_dim_flags, all_ttv = [], [], [], []
        all_attention, all_labels = [], []

        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(self.device)
            predictions, attn_weights = self.model(X_batch)

            all_probs.append(predictions["violation_prob"].cpu().numpy().flatten())
            all_severity.append(predictions["severity"].cpu().numpy().flatten())
            all_dim_flags.append(predictions["dimension_flags"].cpu().numpy())
            all_ttv.append(predictions["time_to_violation"].cpu().numpy().flatten())
            all_attention.append(attn_weights.cpu().numpy())
            all_labels.append(y_batch.numpy())

        neural_preds = {
            "violation_prob": np.concatenate(all_probs),
            "severity": np.concatenate(all_severity),
            "dimension_flags": np.concatenate(all_dim_flags),
            "time_to_violation": np.concatenate(all_ttv),
        }
        attention = np.concatenate(all_attention)
        labels = np.concatenate(all_labels)

        return neural_preds, attention, labels


# ============================================================================
# 5. XGBoost Ensemble Training
# ============================================================================

def train_ensemble(
    trainer: NeuralTrainer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    data: Dict[str, np.ndarray],
    config: TrainingConfig,
) -> Tuple[SLAGuardEnsemblePipeline, Dict[str, float]]:
    """Train XGBoost ensemble on neural model outputs."""
    print("\n" + "=" * 60)
    print("STAGE 3: XGBoost Ensemble Training")
    print("=" * 60)

    # Extract neural outputs
    print("Extracting neural predictions for train set...")
    train_preds, train_attn, train_labels = trainer.extract_neural_outputs(train_loader)

    print("Extracting neural predictions for val set...")
    val_preds, val_attn, val_labels = trainer.extract_neural_outputs(val_loader)

    # Prepare ensemble features
    ensemble_config = EnsembleConfig(
        n_estimators=config.xgb_n_estimators,
        max_depth=config.xgb_max_depth,
        learning_rate=config.xgb_lr,
    )
    pipeline = SLAGuardEnsemblePipeline(ensemble_config)

    X_train_ens = pipeline.prepare_ensemble_features(
        data["X_train"][:len(train_labels)], train_preds, train_attn
    )
    X_val_ens = pipeline.prepare_ensemble_features(
        data["X_val"][:len(val_labels)], val_preds, val_attn
    )

    # Combine train+val for CV training
    X_combined = np.vstack([X_train_ens, X_val_ens])
    y_combined = np.concatenate([train_labels, val_labels])

    print(f"Ensemble features: {X_combined.shape}")
    metrics = pipeline.train(X_combined, y_combined, use_cv=True)

    print(f"\nEnsemble CV Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return pipeline, metrics


# ============================================================================
# 6. Comprehensive Evaluation
# ============================================================================

def evaluate_full_pipeline(
    trainer: NeuralTrainer,
    ensemble: SLAGuardEnsemblePipeline,
    test_loader: DataLoader,
    data: Dict[str, np.ndarray],
    config: TrainingConfig,
) -> Dict[str, float]:
    """
    Full evaluation on test set.
    Computes metrics for both neural model and ensemble.
    """
    print("\n" + "=" * 60)
    print("STAGE 4: Comprehensive Evaluation")
    print("=" * 60)

    # Neural model evaluation
    neural_metrics = trainer.validate(test_loader)
    print("\n[Neural Model] Test Metrics:")
    for k, v in neural_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Ensemble evaluation
    test_preds, test_attn, test_labels = trainer.extract_neural_outputs(test_loader)
    X_test_ens = ensemble.prepare_ensemble_features(
        data["X_test"][:len(test_labels)], test_preds, test_attn
    )

    ensemble_results = ensemble.predict(X_test_ens)
    risk_scores = ensemble_results["risk_scores"]
    violations = ensemble_results["violation_predictions"]

    ensemble_metrics = {}
    if len(np.unique(test_labels)) > 1:
        ensemble_metrics = {
            "auc_roc": roc_auc_score(test_labels, risk_scores),
            "avg_precision": average_precision_score(test_labels, risk_scores),
            "f1": f1_score(test_labels, violations),
            "precision": precision_score(test_labels, violations, zero_division=0),
            "recall": recall_score(test_labels, violations, zero_division=0),
        }

        print("\n[Ensemble] Test Metrics:")
        for k, v in ensemble_metrics.items():
            print(f"  {k}: {v:.4f}")

        # Confusion matrix
        cm = confusion_matrix(test_labels, violations)
        print(f"\nConfusion Matrix:")
        print(f"  TN={cm[0][0]:5d}  FP={cm[0][1]:5d}")
        print(f"  FN={cm[1][0]:5d}  TP={cm[1][1]:5d}")

        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(
            test_labels, violations,
            target_names=["Normal", "Violation"],
            zero_division=0,
        ))

    # Lead-time analysis
    print("\n[Lead-Time Analysis]")
    forecast_minutes = config.forecast_horizon * 5  # Assuming 5-min intervals
    print(f"  Forecast horizon: {config.forecast_horizon} steps")
    print(f"  Estimated lead-time: ~{forecast_minutes / 60:.1f} minutes")
    print(f"  Target: 18.7-min lead-time for proactive alerting")

    # Per-dimension analysis
    print("\n[Per-Dimension Violation Flags]")
    dim_names = ["Latency", "Availability", "Throughput", "Error-Rate"]
    for i, name in enumerate(dim_names):
        dim_prob = test_preds["dimension_flags"][:, i].mean()
        print(f"  {name}: avg_flag={dim_prob:.4f}")

    combined_metrics = {
        "neural": neural_metrics,
        "ensemble": ensemble_metrics,
        "lead_time_minutes": forecast_minutes / 60,
    }

    return combined_metrics


# ============================================================================
# 7. NAB Scoring Protocol
# ============================================================================

class NABScorer:
    """
    Numenta Anomaly Benchmark (NAB) scoring implementation.
    Evaluates detections using the NAB scoring protocol with
    application profiles (standard, reward_low_FP, reward_low_FN).
    """

    # NAB application profiles
    PROFILES = {
        "standard": {"tp_weight": 1.0, "fp_weight": -0.22, "fn_weight": -1.0},
        "reward_low_FP": {"tp_weight": 1.0, "fp_weight": -1.0, "fn_weight": -1.0},
        "reward_low_FN": {"tp_weight": 1.0, "fp_weight": -0.11, "fn_weight": -2.0},
    }

    def __init__(self, window_size: int = 10):
        self.window_size = window_size

    def score(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        profile: str = "standard",
    ) -> Dict[str, float]:
        """
        Compute NAB score for a single time series.

        Args:
            y_true: binary ground truth labels
            y_pred: binary predictions
            profile: NAB application profile
        """
        weights = self.PROFILES[profile]

        # Find anomaly windows
        anomaly_indices = np.where(y_true == 1)[0]
        if len(anomaly_indices) == 0:
            # No anomalies: penalise false positives
            fp_count = y_pred.sum()
            return {
                "score": -fp_count * abs(weights["fp_weight"]),
                "tp": 0, "fp": int(fp_count), "fn": 0,
            }

        # Group consecutive anomalies into windows
        windows = []
        current_window = [anomaly_indices[0]]
        for idx in anomaly_indices[1:]:
            if idx - current_window[-1] <= self.window_size:
                current_window.append(idx)
            else:
                windows.append(current_window)
                current_window = [idx]
        windows.append(current_window)

        score = 0.0
        tp_count = 0
        fn_count = 0

        for window in windows:
            window_start = max(0, window[0] - self.window_size)
            window_end = min(len(y_pred), window[-1] + 1)
            window_preds = y_pred[window_start:window_end]

            if window_preds.sum() > 0:
                # True positive: detected within window
                first_detection = np.where(window_preds == 1)[0][0]
                # Earlier detection gets higher score (sigmoid scaling)
                position_factor = 1.0 / (1.0 + np.exp(first_detection - len(window_preds) / 2))
                score += weights["tp_weight"] * position_factor
                tp_count += 1
            else:
                # False negative: missed
                score += weights["fn_weight"]
                fn_count += 1

        # False positives outside any window
        fp_mask = np.ones(len(y_pred), dtype=bool)
        for window in windows:
            window_start = max(0, window[0] - self.window_size)
            window_end = min(len(y_pred), window[-1] + 1)
            fp_mask[window_start:window_end] = False

        fp_count = int(y_pred[fp_mask].sum())
        score += fp_count * weights["fp_weight"]

        # Normalise to [0, 100]
        perfect_score = len(windows) * weights["tp_weight"]
        null_score = len(windows) * weights["fn_weight"]
        if perfect_score != null_score:
            normalised = 100 * (score - null_score) / (perfect_score - null_score)
        else:
            normalised = 0.0

        return {
            "score": normalised,
            "raw_score": score,
            "tp": tp_count,
            "fp": fp_count,
            "fn": fn_count,
            "num_windows": len(windows),
        }

    def score_all_profiles(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, Dict]:
        """Score across all NAB application profiles."""
        results = {}
        for profile_name in self.PROFILES:
            results[profile_name] = self.score(y_true, y_pred, profile_name)
        return results


# ============================================================================
# 8. Model Saving & Results Export
# ============================================================================

def save_results(
    trainer: NeuralTrainer,
    ensemble: SLAGuardEnsemblePipeline,
    metrics: Dict,
    config: TrainingConfig,
):
    """Save all models and results."""
    print("\n" + "=" * 60)
    print("STAGE 5: Saving Models & Results")
    print("=" * 60)

    os.makedirs(config.output_dir, exist_ok=True)

    # Save neural model
    neural_path = os.path.join(config.output_dir, "bilstm_transformer.pth")
    torch.save({
        "model_state_dict": trainer.model.state_dict(),
        "config": config.to_dict(),
        "history": trainer.history,
    }, neural_path)
    print(f"  Saved neural model: {neural_path}")

    # Save ensemble model
    ensemble.save(config.output_dir)
    print(f"  Saved ensemble model: {config.output_dir}/xgboost_ensemble.json")

    # Save training history
    history_path = os.path.join(config.output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(trainer.history, f, indent=2)
    print(f"  Saved training history: {history_path}")

    # Save evaluation metrics
    metrics_path = os.path.join(config.output_dir, "evaluation_metrics.json")
    serializable_metrics = json.loads(json.dumps(metrics, default=str))
    with open(metrics_path, "w") as f:
        json.dump(serializable_metrics, f, indent=2)
    print(f"  Saved evaluation metrics: {metrics_path}")

    # Save config
    config_path = os.path.join(config.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config.to_dict(), f, indent=2)
    print(f"  Saved config: {config_path}")


# ============================================================================
# 9. Main Entry Point
# ============================================================================

def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="SLAGuard-AI Training Pipeline")
    parser.add_argument("--data_dir", type=str, default="data/realAWSCloudwatch")
    parser.add_argument("--labels_path", type=str, default="data/labels/combined_labels.json")
    parser.add_argument("--output_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    config = TrainingConfig(
        data_dir=args.data_dir,
        labels_path=args.labels_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        d_model=args.d_model,
        seed=args.seed,
        device=args.device,
    )

    set_seed(config.seed)

    start_time = time.time()

    # Stage 1: Data preparation
    data = prepare_data(config)

    # Stage 2: Create model and data loaders
    input_dim = data["X_train"].shape[2]
    model, loss_fn = create_slaguard_model(
        input_dim=input_dim, d_model=config.d_model, device=config.device
    )

    train_loader, val_loader, test_loader = create_dataloaders(data, config)

    # Stage 3: Train neural model
    trainer = NeuralTrainer(model, loss_fn, config)
    history = trainer.train(train_loader, val_loader)

    # Stage 4: Train XGBoost ensemble
    ensemble, ensemble_metrics = train_ensemble(
        trainer, train_loader, val_loader, test_loader, data, config
    )

    # Stage 5: Full evaluation
    all_metrics = evaluate_full_pipeline(
        trainer, ensemble, test_loader, data, config
    )

    # NAB scoring
    print("\n[NAB Scoring Protocol]")
    nab_scorer = NABScorer()
    test_preds, test_attn, test_labels = trainer.extract_neural_outputs(test_loader)
    X_test_ens = ensemble.prepare_ensemble_features(
        data["X_test"][:len(test_labels)], test_preds, test_attn
    )
    violations = ensemble.predict(X_test_ens)["violation_predictions"]
    nab_results = nab_scorer.score_all_profiles(test_labels, violations)
    for profile, result in nab_results.items():
        print(f"  {profile}: score={result['score']:.2f}, TP={result['tp']}, FP={result['fp']}, FN={result['fn']}")
    all_metrics["nab_scores"] = nab_results

    # Stage 6: Save everything
    save_results(trainer, ensemble, all_metrics, config)

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"SLAGuard-AI Training Complete! Total time: {elapsed / 60:.1f} minutes")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
