"""
SLAGuard-AI: XGBoost Ensemble Violation Risk Scorer
=====================================================
Ensemble layer that combines Bi-LSTM+Transformer neural predictions with
gradient-boosted decision trees for robust SLA violation risk scoring.

The XGBoost ensemble:
  1. Takes Bi-LSTM+Transformer hidden features + raw statistical features
  2. Applies gradient boosting for non-linear risk calibration
  3. Produces a calibrated violation risk score [0, 1]
  4. Provides SHAP-based interpretability for each prediction

This two-stage approach improves precision on edge cases where the neural
model may be uncertain, by leveraging XGBoost's strength on tabular features.

References:
- Addresses Limitation #1: Multi-metric violation forecasting ensemble
- Addresses Limitation #2: Robust scoring validated on NAB CloudWatch benchmark
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
)


# ============================================================================
# 1. Feature Extractor for XGBoost Ensemble
# ============================================================================

class EnsembleFeatureExtractor:
    """
    Extract tabular features for the XGBoost ensemble layer.
    Combines neural model outputs with handcrafted statistical features.
    """

    def __init__(self):
        self.feature_names: List[str] = []

    def extract_neural_features(
        self,
        violation_probs: np.ndarray,
        severity_scores: np.ndarray,
        dimension_flags: np.ndarray,
        ttv_estimates: np.ndarray,
        attention_weights: np.ndarray,
    ) -> np.ndarray:
        """
        Extract features from Bi-LSTM+Transformer predictions.

        Args:
            violation_probs: (N,) — predicted violation probabilities
            severity_scores: (N,) — predicted severity
            dimension_flags: (N, 4) — per-dimension violation flags
            ttv_estimates: (N,) — time-to-violation estimates
            attention_weights: (N, seq_len) — temporal attention weights

        Returns:
            (N, num_neural_features) — neural feature matrix
        """
        features = []
        names = []

        # Direct neural predictions
        features.append(violation_probs.reshape(-1, 1))
        names.append("nn_violation_prob")

        features.append(severity_scores.reshape(-1, 1))
        names.append("nn_severity")

        features.append(ttv_estimates.reshape(-1, 1))
        names.append("nn_ttv")

        # Per-dimension flags
        for i, dim_name in enumerate(["latency", "availability", "throughput", "error_rate"]):
            features.append(dimension_flags[:, i].reshape(-1, 1))
            names.append(f"nn_dim_{dim_name}")

        # Attention statistics (model confidence indicators)
        attn_max = attention_weights.max(axis=1).reshape(-1, 1)
        attn_std = attention_weights.std(axis=1).reshape(-1, 1)
        attn_entropy = -np.sum(
            attention_weights * np.log(attention_weights + 1e-8), axis=1
        ).reshape(-1, 1)
        attn_peak_pos = attention_weights.argmax(axis=1).reshape(-1, 1) / attention_weights.shape[1]

        features.extend([attn_max, attn_std, attn_entropy, attn_peak_pos])
        names.extend(["attn_max", "attn_std", "attn_entropy", "attn_peak_position"])

        self.feature_names = names
        return np.hstack(features)

    def extract_statistical_features(
        self, sequences: np.ndarray
    ) -> np.ndarray:
        """
        Extract handcrafted statistical features from raw input sequences.

        Args:
            sequences: (N, seq_len, num_features) — input sequences

        Returns:
            (N, num_stat_features) — statistical feature matrix
        """
        N, seq_len, n_feat = sequences.shape
        features = []
        names = []

        # Global statistics per feature (aggregated over time axis)
        for feat_idx in range(min(n_feat, 3)):  # First 3 features (norm_minmax, norm_robust, z_score)
            feat_data = sequences[:, :, feat_idx]  # (N, seq_len)
            feat_prefix = f"feat{feat_idx}"

            features.append(feat_data.mean(axis=1).reshape(-1, 1))
            names.append(f"{feat_prefix}_mean")

            features.append(feat_data.std(axis=1).reshape(-1, 1))
            names.append(f"{feat_prefix}_std")

            features.append(feat_data.min(axis=1).reshape(-1, 1))
            names.append(f"{feat_prefix}_min")

            features.append(feat_data.max(axis=1).reshape(-1, 1))
            names.append(f"{feat_prefix}_max")

            features.append(np.median(feat_data, axis=1).reshape(-1, 1))
            names.append(f"{feat_prefix}_median")

            # Trend: slope of linear fit
            x_axis = np.arange(seq_len)
            slopes = np.array([
                np.polyfit(x_axis, feat_data[i], 1)[0] for i in range(N)
            ]).reshape(-1, 1)
            features.append(slopes)
            names.append(f"{feat_prefix}_trend")

            # Last vs first ratio (momentum)
            start_mean = feat_data[:, :seq_len // 4].mean(axis=1)
            end_mean = feat_data[:, -seq_len // 4:].mean(axis=1)
            momentum = (end_mean - start_mean).reshape(-1, 1)
            features.append(momentum)
            names.append(f"{feat_prefix}_momentum")

            # Volatility (std of differences)
            diffs = np.diff(feat_data, axis=1)
            volatility = diffs.std(axis=1).reshape(-1, 1)
            features.append(volatility)
            names.append(f"{feat_prefix}_volatility")

        # Cross-feature correlations
        if n_feat >= 2:
            for i in range(min(n_feat - 1, 2)):
                for j in range(i + 1, min(n_feat, 3)):
                    corr = np.array([
                        np.corrcoef(sequences[k, :, i], sequences[k, :, j])[0, 1]
                        for k in range(N)
                    ])
                    corr = np.nan_to_num(corr).reshape(-1, 1)
                    features.append(corr)
                    names.append(f"corr_feat{i}_feat{j}")

        self.feature_names.extend(names)
        return np.hstack(features)

    def combine_features(
        self,
        neural_features: np.ndarray,
        statistical_features: np.ndarray,
    ) -> np.ndarray:
        """Combine neural and statistical features."""
        return np.hstack([neural_features, statistical_features])


# ============================================================================
# 2. XGBoost Ensemble Risk Scorer
# ============================================================================

@dataclass
class EnsembleConfig:
    """Configuration for the XGBoost ensemble."""
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 3
    gamma: float = 0.1
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    scale_pos_weight: float = 5.0  # Handle class imbalance
    early_stopping_rounds: int = 50
    n_folds: int = 5
    calibrate: bool = True
    threshold_search: bool = True


class XGBoostEnsembleScorer:
    """
    XGBoost ensemble that combines neural model predictions with statistical
    features for calibrated SLA violation risk scoring.
    """

    def __init__(self, config: Optional[EnsembleConfig] = None):
        self.config = config or EnsembleConfig()
        self.model: Optional[xgb.XGBClassifier] = None
        self.calibrated_model: Optional[CalibratedClassifierCV] = None
        self.optimal_threshold: float = 0.5
        self.feature_names: List[str] = []
        self.feature_importances_: Optional[np.ndarray] = None
        self.cv_results_: List[Dict[str, float]] = []

    def _create_base_model(self) -> xgb.XGBClassifier:
        """Create base XGBoost classifier."""
        return xgb.XGBClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            min_child_weight=self.config.min_child_weight,
            gamma=self.config.gamma,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
            scale_pos_weight=self.config.scale_pos_weight,
            objective="binary:logistic",
            eval_metric=["auc", "aucpr"],
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "XGBoostEnsembleScorer":
        """
        Train the XGBoost ensemble with optional cross-validation.

        Args:
            X_train: (N, num_features) — combined neural + statistical features
            y_train: (N,) — binary labels
            X_val: optional validation features
            y_val: optional validation labels
            feature_names: optional feature name list
        """
        self.feature_names = feature_names or [f"f{i}" for i in range(X_train.shape[1])]

        # Create and train base model
        self.model = self._create_base_model()

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = 50

        self.model.fit(X_train, y_train, **fit_params)

        # Store feature importances
        self.feature_importances_ = self.model.feature_importances_

        # Calibrate probabilities
        if self.config.calibrate and X_val is not None:
            self.calibrated_model = CalibratedClassifierCV(
                self.model, method="isotonic", cv="prefit"
            )
            self.calibrated_model.fit(X_val, y_val)

        # Find optimal threshold
        if self.config.threshold_search:
            val_X = X_val if X_val is not None else X_train
            val_y = y_val if y_val is not None else y_train
            self.optimal_threshold = self._find_optimal_threshold(val_X, val_y)

        return self

    def fit_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "XGBoostEnsembleScorer":
        """
        Train with stratified cross-validation for robust evaluation.
        """
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        skf = StratifiedKFold(
            n_splits=self.config.n_folds, shuffle=True, random_state=42
        )

        oof_predictions = np.zeros(len(y))
        fold_models = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_fold_train, X_fold_val = X[train_idx], X[val_idx]
            y_fold_train, y_fold_val = y[train_idx], y[val_idx]

            fold_model = self._create_base_model()
            fold_model.fit(
                X_fold_train, y_fold_train,
                eval_set=[(X_fold_val, y_fold_val)],
                verbose=0,
            )
            fold_models.append(fold_model)

            fold_probs = fold_model.predict_proba(X_fold_val)[:, 1]
            oof_predictions[val_idx] = fold_probs

            fold_metrics = {
                "fold": fold,
                "auc": roc_auc_score(y_fold_val, fold_probs),
                "ap": average_precision_score(y_fold_val, fold_probs),
                "f1": f1_score(y_fold_val, (fold_probs >= 0.5).astype(int)),
            }
            self.cv_results_.append(fold_metrics)
            print(f"  Fold {fold}: AUC={fold_metrics['auc']:.4f}, AP={fold_metrics['ap']:.4f}")

        # Train final model on full data
        self.model = self._create_base_model()
        self.model.fit(X, y, verbose=0)
        self.feature_importances_ = self.model.feature_importances_

        # Find threshold from OOF predictions
        self.optimal_threshold = self._find_optimal_threshold_from_probs(
            oof_predictions, y
        )

        return self

    def predict_risk_score(self, X: np.ndarray) -> np.ndarray:
        """
        Predict calibrated violation risk scores in [0, 1].

        Args:
            X: (N, num_features)
        Returns:
            (N,) — risk scores
        """
        if self.calibrated_model is not None:
            return self.calibrated_model.predict_proba(X)[:, 1]
        return self.model.predict_proba(X)[:, 1]

    def predict_violations(
        self, X: np.ndarray, threshold: Optional[float] = None
    ) -> np.ndarray:
        """
        Predict binary violation labels using optimal or custom threshold.
        """
        thresh = threshold or self.optimal_threshold
        scores = self.predict_risk_score(X)
        return (scores >= thresh).astype(int)

    def _find_optimal_threshold(self, X: np.ndarray, y: np.ndarray) -> float:
        """Find threshold maximising F1 score."""
        probs = self.predict_risk_score(X)
        return self._find_optimal_threshold_from_probs(probs, y)

    def _find_optimal_threshold_from_probs(
        self, probs: np.ndarray, y: np.ndarray
    ) -> float:
        """Find threshold maximising F1 from pre-computed probabilities."""
        precisions, recalls, thresholds = precision_recall_curve(y, probs)
        f1_scores = np.where(
            (precisions + recalls) > 0,
            2 * (precisions * recalls) / (precisions + recalls),
            0,
        )
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        print(f"  Optimal threshold: {best_threshold:.4f} (F1={f1_scores[best_idx]:.4f})")
        return float(best_threshold)

    def get_feature_importance_report(self, top_k: int = 20) -> pd.DataFrame:
        """Get sorted feature importance report."""
        if self.feature_importances_ is None:
            raise ValueError("Model not trained yet")

        importance_df = pd.DataFrame({
            "feature": self.feature_names[:len(self.feature_importances_)],
            "importance": self.feature_importances_,
        }).sort_values("importance", ascending=False)

        return importance_df.head(top_k)

    def save_model(self, path: str):
        """Save trained XGBoost model to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)
        # Save metadata
        meta = {
            "optimal_threshold": self.optimal_threshold,
            "feature_names": self.feature_names,
            "cv_results": self.cv_results_,
        }
        meta_path = path.replace(".json", "_meta.json").replace(".ubj", "_meta.json")
        if not meta_path.endswith("_meta.json"):
            meta_path = path + "_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    def load_model(self, path: str):
        """Load trained XGBoost model from file."""
        self.model = xgb.XGBClassifier()
        self.model.load_model(path)
        meta_path = path.replace(".json", "_meta.json").replace(".ubj", "_meta.json")
        if not meta_path.endswith("_meta.json"):
            meta_path = path + "_meta.json"
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.optimal_threshold = meta.get("optimal_threshold", 0.5)
            self.feature_names = meta.get("feature_names", [])
            self.cv_results_ = meta.get("cv_results", [])


# ============================================================================
# 3. SHAP Interpretability Module
# ============================================================================

class SHAPInterpreter:
    """
    SHAP-based interpretability for the XGBoost ensemble.
    Provides local and global explanations for violation predictions.
    """

    def __init__(self, model: xgb.XGBClassifier, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self._explainer = None

    def _get_explainer(self):
        """Lazy-load SHAP TreeExplainer."""
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def explain_prediction(self, x: np.ndarray) -> Dict[str, Any]:
        """
        Explain a single prediction.

        Args:
            x: (1, num_features) or (num_features,)
        Returns:
            dict with shap_values, base_value, top_contributors
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        explainer = self._get_explainer()
        shap_values = explainer.shap_values(x)

        # Get top contributing features
        abs_shap = np.abs(shap_values[0])
        sorted_idx = np.argsort(abs_shap)[::-1]

        top_contributors = []
        for idx in sorted_idx[:10]:
            top_contributors.append({
                "feature": self.feature_names[idx] if idx < len(self.feature_names) else f"f{idx}",
                "shap_value": float(shap_values[0][idx]),
                "feature_value": float(x[0][idx]),
                "direction": "increases_risk" if shap_values[0][idx] > 0 else "decreases_risk",
            })

        return {
            "shap_values": shap_values[0].tolist(),
            "base_value": float(explainer.expected_value),
            "top_contributors": top_contributors,
        }

    def global_importance(self, X: np.ndarray, max_samples: int = 1000) -> pd.DataFrame:
        """
        Compute global SHAP-based feature importance.

        Args:
            X: (N, num_features) — dataset sample
            max_samples: max samples for SHAP computation
        Returns:
            DataFrame with mean absolute SHAP values per feature
        """
        if len(X) > max_samples:
            indices = np.random.choice(len(X), max_samples, replace=False)
            X = X[indices]

        explainer = self._get_explainer()
        shap_values = explainer.shap_values(X)

        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        return pd.DataFrame({
            "feature": self.feature_names[:len(mean_abs_shap)],
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False)


# ============================================================================
# 4. End-to-End Ensemble Pipeline
# ============================================================================

class SLAGuardEnsemblePipeline:
    """
    Complete ensemble pipeline that orchestrates:
      1. Neural model inference (Bi-LSTM+Transformer)
      2. Feature extraction (neural + statistical)
      3. XGBoost risk scoring
      4. SHAP interpretability
    """

    def __init__(self, config: Optional[EnsembleConfig] = None):
        self.config = config or EnsembleConfig()
        self.feature_extractor = EnsembleFeatureExtractor()
        self.scorer = XGBoostEnsembleScorer(self.config)
        self.interpreter: Optional[SHAPInterpreter] = None

    def prepare_ensemble_features(
        self,
        sequences: np.ndarray,
        neural_predictions: dict,
        attention_weights: np.ndarray,
    ) -> np.ndarray:
        """
        Prepare combined features for XGBoost from neural model outputs.

        Args:
            sequences: (N, seq_len, n_features) — input sequences
            neural_predictions: dict from Bi-LSTM+Transformer
            attention_weights: (N, seq_len)
        Returns:
            (N, total_features) — combined feature matrix
        """
        neural_features = self.feature_extractor.extract_neural_features(
            violation_probs=neural_predictions["violation_prob"],
            severity_scores=neural_predictions["severity"],
            dimension_flags=neural_predictions["dimension_flags"],
            ttv_estimates=neural_predictions["time_to_violation"],
            attention_weights=attention_weights,
        )

        statistical_features = self.feature_extractor.extract_statistical_features(sequences)

        combined = self.feature_extractor.combine_features(
            neural_features, statistical_features
        )

        return combined

    def train(
        self,
        X_combined: np.ndarray,
        y: np.ndarray,
        use_cv: bool = True,
    ) -> Dict[str, float]:
        """
        Train the XGBoost ensemble.

        Args:
            X_combined: (N, total_features) — combined features
            y: (N,) — binary labels
            use_cv: whether to use cross-validation
        Returns:
            metrics dict
        """
        feature_names = self.feature_extractor.feature_names

        if use_cv:
            self.scorer.fit_cv(X_combined, y, feature_names=feature_names)
        else:
            # Simple train/val split
            split_idx = int(len(X_combined) * 0.8)
            self.scorer.fit(
                X_combined[:split_idx], y[:split_idx],
                X_combined[split_idx:], y[split_idx:],
                feature_names=feature_names,
            )

        # Compute final metrics
        risk_scores = self.scorer.predict_risk_score(X_combined)
        predictions = self.scorer.predict_violations(X_combined)

        metrics = {
            "auc_roc": roc_auc_score(y, risk_scores),
            "avg_precision": average_precision_score(y, risk_scores),
            "f1": f1_score(y, predictions),
            "precision": precision_score(y, predictions),
            "recall": recall_score(y, predictions),
            "optimal_threshold": self.scorer.optimal_threshold,
        }

        # Initialize SHAP interpreter
        self.interpreter = SHAPInterpreter(
            self.scorer.model, feature_names
        )

        return metrics

    def predict(self, X_combined: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Generate violation risk predictions.

        Returns:
            dict with risk_scores, violation_predictions, threshold
        """
        return {
            "risk_scores": self.scorer.predict_risk_score(X_combined),
            "violation_predictions": self.scorer.predict_violations(X_combined),
            "threshold": self.scorer.optimal_threshold,
        }

    def explain(self, X_single: np.ndarray) -> Dict[str, Any]:
        """Generate SHAP explanation for a single prediction."""
        if self.interpreter is None:
            raise ValueError("Train the model first")
        return self.interpreter.explain_prediction(X_single)

    def save(self, model_dir: str):
        """Save ensemble model."""
        os.makedirs(model_dir, exist_ok=True)
        self.scorer.save_model(os.path.join(model_dir, "xgboost_ensemble.json"))

    def load(self, model_dir: str):
        """Load ensemble model."""
        self.scorer.load_model(os.path.join(model_dir, "xgboost_ensemble.json"))


if __name__ == "__main__":
    # Quick verification with synthetic data
    N, seq_len, n_feat = 500, 64, 22
    X_seq = np.random.randn(N, seq_len, n_feat).astype(np.float32)
    y = (np.random.rand(N) > 0.85).astype(np.float32)

    # Simulated neural model outputs
    neural_preds = {
        "violation_prob": np.random.rand(N).astype(np.float32),
        "severity": np.random.rand(N).astype(np.float32),
        "dimension_flags": np.random.rand(N, 4).astype(np.float32),
        "time_to_violation": np.random.rand(N).astype(np.float32) * 30,
    }
    attn = np.random.dirichlet(np.ones(seq_len), size=N).astype(np.float32)

    pipeline = SLAGuardEnsemblePipeline()
    X_combined = pipeline.prepare_ensemble_features(X_seq, neural_preds, attn)
    print(f"Combined features shape: {X_combined.shape}")

    metrics = pipeline.train(X_combined, y, use_cv=True)
    print(f"\nEnsemble metrics: {json.dumps(metrics, indent=2)}")

    importance = pipeline.scorer.get_feature_importance_report(top_k=10)
    print(f"\nTop features:\n{importance}")
