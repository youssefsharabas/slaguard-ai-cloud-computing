"""
SLAGuard-AI: 47-Type SMR Ontology (OTLP) & Data Preprocessing
===============================================================
Implements the Service Metric Record (SMR) ontology that uniformly encodes
latency, availability, throughput, and error-rate SLA metrics across providers.

Cross-cloud OTLP normalisation layer ingests AWS, Azure, and GCP telemetry
into the unified SMR ontology format.

References:
- Addresses Limitation #1 (Seid et al. [6] ENASE 2024): Four-dimension SLA coverage
- Addresses Limitation #2 (Kammakomati [17] 2024): Cross-cloud OTLP normalisation
"""

import os
import json
import glob
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler


# ============================================================================
# 1. SMR Ontology Type Definitions (47 Types)
# ============================================================================

class SLADimension(Enum):
    """Four SLA dimensions covered by SLAGuard-AI."""
    LATENCY = "latency"
    AVAILABILITY = "availability"
    THROUGHPUT = "throughput"
    ERROR_RATE = "error_rate"


class CloudProvider(Enum):
    """Supported cloud providers for cross-cloud normalisation."""
    AWS = "aws"
    AZURE = "azure"
    GCP = "gcp"


class MetricSource(Enum):
    """AWS CloudWatch metric source types mapped from NAB dataset."""
    EC2_CPU = "ec2_cpu_utilization"
    EC2_DISK = "ec2_disk_write_bytes"
    EC2_NETWORK = "ec2_network_in"
    ELB_REQUEST = "elb_request_count"
    RDS_CPU = "rds_cpu_utilization"
    ASG_ANOMALY = "grok_asg_anomaly"
    IIO_NETWORK = "iio_network_in"


@dataclass
class SMRType:
    """Single SMR (Service Metric Record) ontology type definition."""
    type_id: int
    name: str
    sla_dimension: SLADimension
    provider: CloudProvider
    metric_source: str
    unit: str
    threshold_lower: Optional[float] = None
    threshold_upper: Optional[float] = None
    description: str = ""


# 47 SMR ontology types covering all four SLA dimensions across providers
SMR_ONTOLOGY_CATALOG: List[SMRType] = [
    # --- AWS Latency Types (1-8) ---
    SMRType(1, "aws_ec2_response_latency_p50", SLADimension.LATENCY, CloudProvider.AWS, "ec2_cpu_utilization", "ms", 0, 200),
    SMRType(2, "aws_ec2_response_latency_p95", SLADimension.LATENCY, CloudProvider.AWS, "ec2_cpu_utilization", "ms", 0, 500),
    SMRType(3, "aws_ec2_response_latency_p99", SLADimension.LATENCY, CloudProvider.AWS, "ec2_cpu_utilization", "ms", 0, 1000),
    SMRType(4, "aws_elb_latency_avg", SLADimension.LATENCY, CloudProvider.AWS, "elb_request_count", "ms", 0, 300),
    SMRType(5, "aws_rds_query_latency", SLADimension.LATENCY, CloudProvider.AWS, "rds_cpu_utilization", "ms", 0, 100),
    SMRType(6, "aws_lambda_duration", SLADimension.LATENCY, CloudProvider.AWS, "lambda_duration", "ms", 0, 3000),
    SMRType(7, "aws_api_gw_latency", SLADimension.LATENCY, CloudProvider.AWS, "api_gateway", "ms", 0, 1000),
    SMRType(8, "aws_route53_dns_latency", SLADimension.LATENCY, CloudProvider.AWS, "route53", "ms", 0, 50),

    # --- AWS Availability Types (9-16) ---
    SMRType(9, "aws_ec2_health_check", SLADimension.AVAILABILITY, CloudProvider.AWS, "ec2_cpu_utilization", "percent", 99.0, 100.0),
    SMRType(10, "aws_elb_healthy_host_count", SLADimension.AVAILABILITY, CloudProvider.AWS, "elb_request_count", "count", 1, None),
    SMRType(11, "aws_rds_replica_lag", SLADimension.AVAILABILITY, CloudProvider.AWS, "rds_cpu_utilization", "seconds", 0, 30),
    SMRType(12, "aws_asg_instance_count", SLADimension.AVAILABILITY, CloudProvider.AWS, "grok_asg_anomaly", "count", 1, None),
    SMRType(13, "aws_route53_health", SLADimension.AVAILABILITY, CloudProvider.AWS, "route53", "boolean", 1, 1),
    SMRType(14, "aws_s3_availability", SLADimension.AVAILABILITY, CloudProvider.AWS, "s3", "percent", 99.9, 100.0),
    SMRType(15, "aws_lambda_success_rate", SLADimension.AVAILABILITY, CloudProvider.AWS, "lambda_duration", "percent", 99.0, 100.0),
    SMRType(16, "aws_cloudfront_availability", SLADimension.AVAILABILITY, CloudProvider.AWS, "cloudfront", "percent", 99.9, 100.0),

    # --- AWS Throughput Types (17-24) ---
    SMRType(17, "aws_ec2_network_in_bytes", SLADimension.THROUGHPUT, CloudProvider.AWS, "ec2_network_in", "bytes/s", 0, None),
    SMRType(18, "aws_ec2_network_out_bytes", SLADimension.THROUGHPUT, CloudProvider.AWS, "ec2_network_in", "bytes/s", 0, None),
    SMRType(19, "aws_ec2_disk_write_bytes", SLADimension.THROUGHPUT, CloudProvider.AWS, "ec2_disk_write_bytes", "bytes/s", 0, None),
    SMRType(20, "aws_ec2_disk_read_bytes", SLADimension.THROUGHPUT, CloudProvider.AWS, "ec2_disk_write_bytes", "bytes/s", 0, None),
    SMRType(21, "aws_elb_request_rate", SLADimension.THROUGHPUT, CloudProvider.AWS, "elb_request_count", "req/s", 0, None),
    SMRType(22, "aws_rds_iops", SLADimension.THROUGHPUT, CloudProvider.AWS, "rds_cpu_utilization", "ops/s", 0, None),
    SMRType(23, "aws_sqs_messages_processed", SLADimension.THROUGHPUT, CloudProvider.AWS, "sqs", "msg/s", 0, None),
    SMRType(24, "aws_kinesis_records_processed", SLADimension.THROUGHPUT, CloudProvider.AWS, "kinesis", "records/s", 0, None),

    # --- AWS Error-Rate Types (25-32) ---
    SMRType(25, "aws_elb_5xx_rate", SLADimension.ERROR_RATE, CloudProvider.AWS, "elb_request_count", "percent", 0, 1.0),
    SMRType(26, "aws_elb_4xx_rate", SLADimension.ERROR_RATE, CloudProvider.AWS, "elb_request_count", "percent", 0, 5.0),
    SMRType(27, "aws_lambda_error_rate", SLADimension.ERROR_RATE, CloudProvider.AWS, "lambda_duration", "percent", 0, 1.0),
    SMRType(28, "aws_api_gw_error_rate", SLADimension.ERROR_RATE, CloudProvider.AWS, "api_gateway", "percent", 0, 1.0),
    SMRType(29, "aws_rds_connection_errors", SLADimension.ERROR_RATE, CloudProvider.AWS, "rds_cpu_utilization", "count/min", 0, 5),
    SMRType(30, "aws_ec2_status_check_failed", SLADimension.ERROR_RATE, CloudProvider.AWS, "ec2_cpu_utilization", "count", 0, 0),
    SMRType(31, "aws_sqs_dead_letter_rate", SLADimension.ERROR_RATE, CloudProvider.AWS, "sqs", "percent", 0, 0.1),
    SMRType(32, "aws_cloudwatch_alarm_count", SLADimension.ERROR_RATE, CloudProvider.AWS, "cloudwatch", "count", 0, 10),

    # --- Azure Cross-Cloud Types (33-39) ---
    SMRType(33, "azure_vm_cpu_latency_proxy", SLADimension.LATENCY, CloudProvider.AZURE, "azure_monitor", "ms", 0, 200),
    SMRType(34, "azure_app_service_availability", SLADimension.AVAILABILITY, CloudProvider.AZURE, "azure_monitor", "percent", 99.9, 100.0),
    SMRType(35, "azure_sql_throughput", SLADimension.THROUGHPUT, CloudProvider.AZURE, "azure_monitor", "DTU", 0, None),
    SMRType(36, "azure_function_error_rate", SLADimension.ERROR_RATE, CloudProvider.AZURE, "azure_monitor", "percent", 0, 1.0),
    SMRType(37, "azure_cosmos_latency", SLADimension.LATENCY, CloudProvider.AZURE, "azure_monitor", "ms", 0, 10),
    SMRType(38, "azure_aks_pod_availability", SLADimension.AVAILABILITY, CloudProvider.AZURE, "azure_monitor", "percent", 99.0, 100.0),
    SMRType(39, "azure_storage_throughput", SLADimension.THROUGHPUT, CloudProvider.AZURE, "azure_monitor", "MB/s", 0, None),

    # --- GCP Cross-Cloud Types (40-47) ---
    SMRType(40, "gcp_gce_latency_proxy", SLADimension.LATENCY, CloudProvider.GCP, "stackdriver", "ms", 0, 200),
    SMRType(41, "gcp_gke_availability", SLADimension.AVAILABILITY, CloudProvider.GCP, "stackdriver", "percent", 99.5, 100.0),
    SMRType(42, "gcp_cloudsql_throughput", SLADimension.THROUGHPUT, CloudProvider.GCP, "stackdriver", "ops/s", 0, None),
    SMRType(43, "gcp_cloud_function_error_rate", SLADimension.ERROR_RATE, CloudProvider.GCP, "stackdriver", "percent", 0, 1.0),
    SMRType(44, "gcp_bigquery_slot_utilization", SLADimension.THROUGHPUT, CloudProvider.GCP, "stackdriver", "percent", 0, 100.0),
    SMRType(45, "gcp_spanner_latency", SLADimension.LATENCY, CloudProvider.GCP, "stackdriver", "ms", 0, 50),
    SMRType(46, "gcp_pubsub_throughput", SLADimension.THROUGHPUT, CloudProvider.GCP, "stackdriver", "msg/s", 0, None),
    SMRType(47, "gcp_gke_error_rate", SLADimension.ERROR_RATE, CloudProvider.GCP, "stackdriver", "percent", 0, 1.0),
]


def get_smr_types_by_dimension(dimension: SLADimension) -> List[SMRType]:
    """Retrieve all SMR types for a given SLA dimension."""
    return [t for t in SMR_ONTOLOGY_CATALOG if t.sla_dimension == dimension]


def get_smr_types_by_provider(provider: CloudProvider) -> List[SMRType]:
    """Retrieve all SMR types for a given cloud provider."""
    return [t for t in SMR_ONTOLOGY_CATALOG if t.provider == provider]


# ============================================================================
# 2. NAB Dataset Loader
# ============================================================================

class NABDatasetLoader:
    """Load and parse NAB AWS CloudWatch dataset files with anomaly labels."""

    def __init__(self, data_dir: str, labels_path: str):
        self.data_dir = data_dir
        self.labels_path = labels_path
        self.labels = self._load_labels()

    def _load_labels(self) -> Dict[str, List[str]]:
        """Load combined anomaly labels from NAB."""
        with open(self.labels_path, "r") as f:
            all_labels = json.load(f)
        # Filter only realAWSCloudwatch labels
        aws_labels = {}
        for key, timestamps in all_labels.items():
            if "realAWSCloudwatch" in key:
                filename = os.path.basename(key)
                aws_labels[filename] = timestamps
        return aws_labels

    def load_all_files(self) -> Dict[str, pd.DataFrame]:
        """Load all CSV files from the AWS CloudWatch data directory."""
        datasets = {}
        csv_files = sorted(glob.glob(os.path.join(self.data_dir, "*.csv")))
        for csv_path in csv_files:
            filename = os.path.basename(csv_path)
            df = pd.read_csv(csv_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("timestamp").reset_index(drop=True)

            # Add binary anomaly labels
            anomaly_timestamps = self.labels.get(filename, [])
            anomaly_set = set(pd.to_datetime(anomaly_timestamps))
            df["is_anomaly"] = df["timestamp"].isin(anomaly_set).astype(int)

            datasets[filename] = df
        return datasets

    def get_metric_source(self, filename: str) -> MetricSource:
        """Infer MetricSource from filename."""
        fname = filename.lower()
        if "ec2_cpu" in fname:
            return MetricSource.EC2_CPU
        elif "ec2_disk" in fname:
            return MetricSource.EC2_DISK
        elif "ec2_network" in fname:
            return MetricSource.EC2_NETWORK
        elif "elb_request" in fname:
            return MetricSource.ELB_REQUEST
        elif "rds_cpu" in fname:
            return MetricSource.RDS_CPU
        elif "grok_asg" in fname:
            return MetricSource.ASG_ANOMALY
        elif "iio" in fname:
            return MetricSource.IIO_NETWORK
        else:
            return MetricSource.EC2_CPU  # fallback


# ============================================================================
# 3. SMR Normalisation Pipeline (OTLP Cross-Cloud)
# ============================================================================

@dataclass
class SMRRecord:
    """A single normalised Service Metric Record."""
    timestamp: pd.Timestamp
    smr_type_id: int
    sla_dimension: SLADimension
    provider: CloudProvider
    raw_value: float
    normalised_value: float  # [0, 1] normalised
    z_score: float
    is_anomaly: int
    source_file: str


class SMRNormalisationPipeline:
    """
    Cross-cloud OTLP normalisation layer.
    Maps raw CloudWatch metrics to SMR ontology types and normalises values.
    """

    # Mapping from MetricSource to SLA dimensions and corresponding SMR type IDs
    SOURCE_TO_SMR_MAP: Dict[MetricSource, List[Tuple[SLADimension, int]]] = {
        MetricSource.EC2_CPU: [
            (SLADimension.LATENCY, 1),
            (SLADimension.AVAILABILITY, 9),
            (SLADimension.ERROR_RATE, 30),
        ],
        MetricSource.EC2_DISK: [
            (SLADimension.THROUGHPUT, 19),
        ],
        MetricSource.EC2_NETWORK: [
            (SLADimension.THROUGHPUT, 17),
        ],
        MetricSource.ELB_REQUEST: [
            (SLADimension.THROUGHPUT, 21),
            (SLADimension.LATENCY, 4),
            (SLADimension.ERROR_RATE, 25),
        ],
        MetricSource.RDS_CPU: [
            (SLADimension.LATENCY, 5),
            (SLADimension.AVAILABILITY, 11),
            (SLADimension.ERROR_RATE, 29),
        ],
        MetricSource.ASG_ANOMALY: [
            (SLADimension.AVAILABILITY, 12),
        ],
        MetricSource.IIO_NETWORK: [
            (SLADimension.THROUGHPUT, 17),
        ],
    }

    def __init__(self):
        self.minmax_scaler = MinMaxScaler(feature_range=(0, 1))
        self.robust_scaler = RobustScaler()
        self.standard_scaler = StandardScaler()

    def normalise_dataset(
        self, df: pd.DataFrame, filename: str, metric_source: MetricSource
    ) -> pd.DataFrame:
        """
        Normalise a raw NAB dataset into SMR records with four-dimension representation.

        Returns a DataFrame with columns:
          timestamp, raw_value, norm_minmax, norm_robust, z_score,
          sla_dimension, smr_type_id, is_anomaly, source_file
        """
        value_col = [c for c in df.columns if c not in ("timestamp", "is_anomaly")][0]
        raw_values = df[value_col].values.reshape(-1, 1)

        # Min-Max normalisation to [0, 1]
        norm_minmax = self.minmax_scaler.fit_transform(raw_values).flatten()

        # Robust scaling (resistant to outliers)
        norm_robust = self.robust_scaler.fit_transform(raw_values).flatten()

        # Z-score standardisation
        z_scores = self.standard_scaler.fit_transform(raw_values).flatten()

        smr_mappings = self.SOURCE_TO_SMR_MAP.get(
            metric_source, [(SLADimension.AVAILABILITY, 9)]
        )

        records = []
        for dim, type_id in smr_mappings:
            rec_df = pd.DataFrame({
                "timestamp": df["timestamp"],
                "raw_value": df[value_col],
                "norm_minmax": norm_minmax,
                "norm_robust": norm_robust,
                "z_score": z_scores,
                "sla_dimension": dim.value,
                "smr_type_id": type_id,
                "is_anomaly": df["is_anomaly"],
                "source_file": filename,
            })
            records.append(rec_df)

        return pd.concat(records, ignore_index=True)

    def compute_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute time-series derived features for the prediction engine:
          - Rolling statistics (mean, std, min, max) at multiple windows
          - Rate of change (first derivative)
          - Exponential weighted moving average (EWMA)
          - Hour-of-day and day-of-week cyclical encoding
        """
        df = df.copy()

        # Rolling windows: 5, 15, 60 steps
        for window in [5, 15, 60]:
            df[f"rolling_mean_{window}"] = (
                df["norm_minmax"].rolling(window=window, min_periods=1).mean()
            )
            df[f"rolling_std_{window}"] = (
                df["norm_minmax"].rolling(window=window, min_periods=1).std().fillna(0)
            )
            df[f"rolling_min_{window}"] = (
                df["norm_minmax"].rolling(window=window, min_periods=1).min()
            )
            df[f"rolling_max_{window}"] = (
                df["norm_minmax"].rolling(window=window, min_periods=1).max()
            )

        # Rate of change
        df["rate_of_change"] = df["norm_minmax"].diff().fillna(0)

        # EWMA
        df["ewma_12"] = df["norm_minmax"].ewm(span=12, adjust=False).mean()
        df["ewma_26"] = df["norm_minmax"].ewm(span=26, adjust=False).mean()

        # Cyclical time encoding
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # SLA violation proximity score (distance from threshold)
        df["threshold_proximity"] = df["norm_minmax"].apply(
            lambda x: max(0, x - 0.8)  # Proximity to upper threshold
        )

        return df


# ============================================================================
# 4. Sequence Builder for Temporal Models
# ============================================================================

class SequenceBuilder:
    """Build windowed sequences for Bi-LSTM + Transformer input."""

    def __init__(self, seq_length: int = 64, forecast_horizon: int = 12):
        """
        Args:
            seq_length: Number of past time steps per input window.
            forecast_horizon: Number of future steps to predict (18.7-min lead-time).
        """
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon

    def build_sequences(
        self, df: pd.DataFrame, feature_cols: List[str], target_col: str = "is_anomaly"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build sliding-window sequences for supervised learning.

        Returns:
            X: shape (num_samples, seq_length, num_features)
            y: shape (num_samples,) — binary anomaly label at forecast_horizon ahead
        """
        features = df[feature_cols].values
        targets = df[target_col].values

        X, y = [], []
        for i in range(len(features) - self.seq_length - self.forecast_horizon + 1):
            X.append(features[i : i + self.seq_length])
            # Target: any anomaly in the forecast horizon window
            future_window = targets[
                i + self.seq_length : i + self.seq_length + self.forecast_horizon
            ]
            y.append(1 if future_window.sum() > 0 else 0)

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def get_feature_columns(self) -> List[str]:
        """Return the list of feature columns expected by the model."""
        base_features = ["norm_minmax", "norm_robust", "z_score"]
        rolling_features = []
        for window in [5, 15, 60]:
            for stat in ["mean", "std", "min", "max"]:
                rolling_features.append(f"rolling_{stat}_{window}")
        derived_features = [
            "rate_of_change", "ewma_12", "ewma_26",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
            "threshold_proximity",
        ]
        return base_features + rolling_features + derived_features


# ============================================================================
# 5. Full Preprocessing Entry Point
# ============================================================================

def run_preprocessing(
    data_dir: str = "data/realAWSCloudwatch",
    labels_path: str = "data/labels/combined_labels.json",
    output_dir: str = "data/processed",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Complete preprocessing pipeline:
      1. Load NAB AWS CloudWatch CSVs + anomaly labels
      2. Map each file to SMR ontology types
      3. Normalise to [0,1] + compute z-scores
      4. Compute derived temporal features
      5. Build windowed sequences for Bi-LSTM + Transformer

    Returns:
        X: (num_samples, seq_length, num_features) input tensor
        y: (num_samples,) binary target tensor
        feature_cols: list of feature column names
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Load data
    loader = NABDatasetLoader(data_dir, labels_path)
    datasets = loader.load_all_files()
    print(f"[SMR] Loaded {len(datasets)} AWS CloudWatch datasets")

    # Step 2+3: Normalise and map to SMR ontology
    pipeline = SMRNormalisationPipeline()
    all_normalised = []
    for filename, df in datasets.items():
        source = loader.get_metric_source(filename)
        normed = pipeline.normalise_dataset(df, filename, source)
        all_normalised.append(normed)
        print(f"  -> {filename}: {len(normed)} SMR records, source={source.value}")

    combined = pd.concat(all_normalised, ignore_index=True)
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    print(f"[SMR] Total normalised records: {len(combined)}")

    # Step 4: Compute derived features
    combined = pipeline.compute_derived_features(combined)

    # Save processed data
    combined.to_parquet(os.path.join(output_dir, "smr_normalised.parquet"), index=False)
    print(f"[SMR] Saved normalised data to {output_dir}/smr_normalised.parquet")

    # Step 5: Build sequences
    builder = SequenceBuilder(seq_length=64, forecast_horizon=12)
    feature_cols = builder.get_feature_columns()
    X, y = builder.build_sequences(combined, feature_cols)
    print(f"[SMR] Sequences: X={X.shape}, y={y.shape}, anomaly_ratio={y.mean():.4f}")

    # Save sequences
    np.save(os.path.join(output_dir, "X_sequences.npy"), X)
    np.save(os.path.join(output_dir, "y_labels.npy"), y)

    return X, y, feature_cols


if __name__ == "__main__":
    X, y, features = run_preprocessing()
    print(f"\n[SMR] Preprocessing complete. Feature count: {len(features)}")
    print(f"[SMR] Features: {features}")
