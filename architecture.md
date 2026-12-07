flowchart TB
    subgraph DATA["DATA INGESTION LAYER"]
        direction LR
        AWS["AWS CloudWatch\n(CloudWatch, Lambda,\nRoute 53, Auto Scaling,\nSystems Manager)"]
        AZURE["Azure Monitor\n(App Service, AKS,\nCosmos DB, Functions,\nStorage)"]
        GCP["GCP Stackdriver\n(GCE, GKE, Cloud SQL,\nCloud Functions,\nPub/Sub)"]
        NAB["NAB Benchmark\n17 AWS CloudWatch\nCSV Files + Labels"]
    end

    subgraph OTLP["CROSS-CLOUD OTLP NORMALISATION LAYER"]
        direction TB
        INGEST["Raw Telemetry Ingestion\n(timestamps + values)"]
        ONTOLOGY["47-Type SMR Ontology\nTypes 1-8: Latency\nTypes 9-16: Availability\nTypes 17-24: Throughput\nTypes 25-32: Error Rate\nTypes 33-39: Azure X-Cloud\nTypes 40-47: GCP X-Cloud"]
        NORM["Normalisation Engine\n- MinMax to 0,1\n- Robust Scaling\n- Z-Score Standardisation"]
    end

    subgraph FEATURE["FEATURE ENGINEERING"]
        direction LR
        ROLLING["Rolling Statistics\nmu, sigma, min, max\n@ windows 5, 15, 60"]
        DERIVED["Derived Features\n- Rate of Change\n- EWMA 12, 26\n- Threshold Proximity"]
        CYCLIC["Cyclical Encoding\n- hour sin/cos\n- day-of-week sin/cos"]
        SEQ["Sequence Builder\nWindow=64 steps\nHorizon=12 steps\n~18.7 min lead-time"]
    end

    subgraph NEURAL["HYBRID Bi-LSTM + TRANSFORMER PREDICTION ENGINE"]
        direction TB
        PROJ["Input Projection\nRaw Features to d_model=256"]

        subgraph DUAL["Dual-Branch Encoding"]
            direction LR
            LSTM["Bi-LSTM Encoder\n2-layer, hidden=128\nBidirectional\nCaptures local\nsequential patterns"]
            TRANS["Transformer Encoder\n3 layers, 8 heads\nGELU activation\nSinusoidal pos. encoding\nCaptures long-range\ndependencies"]
        end

        FUSION["Gated Feature Fusion\ngate = sigmoid(W * concat(LSTM, Trans))\nfused = gate * proj(concat(LSTM, Trans))"]
        ATTN["Temporal Attention Pooling\nLearnable attention weights\nover time steps"]

        subgraph HEAD["Multi-Task Prediction Head"]
            direction LR
            VP["P(Violation)\nFocal Loss\nalpha=0.75, gamma=2.0"]
            SEV["Severity\nScore 0 to 1\nMSE Loss"]
            DIM["4-Dim Flags\nL/A/T/E\nBCE Loss"]
            TTV["Time-to-\nViolation\nHuber Loss"]
        end
    end

    subgraph ENSEMBLE["XGBoost ENSEMBLE RISK SCORER"]
        direction TB
        EXTRACT["Feature Extraction\n- Neural predictions: prob, severity, dims, ttv\n- Attention statistics: max, std, entropy, peak\n- Statistical features: trend, momentum, volatility"]
        XGB["XGBoost Classifier\n500 trees, depth=6, lr=0.05\n5-Fold Stratified CV\nIsotonic Calibration"]
        THRESHOLD["Optimal Threshold Search\nPR-curve F1 maximisation"]
        SHAP["SHAP Interpretability\nTreeExplainer\nLocal + Global explanations"]
    end

    subgraph EVAL["EVALUATION AND OUTPUT"]
        direction LR
        METRICS["Metrics\n- AUC-ROC\n- Avg Precision\n- F1 / Precision / Recall"]
        NABSCORE["NAB Scoring Protocol\n- Standard profile\n- Low-FP profile\n- Low-FN profile"]
        ALERT["Proactive Alerts\n~18.7 min lead-time\n4 SLA dimensions\nCalibrated risk 0 to 1"]
    end

    AWS --> INGEST
    AZURE --> INGEST
    GCP --> INGEST
    NAB --> INGEST
    INGEST --> ONTOLOGY
    ONTOLOGY --> NORM

    NORM --> ROLLING
    NORM --> DERIVED
    NORM --> CYCLIC
    ROLLING --> SEQ
    DERIVED --> SEQ
    CYCLIC --> SEQ

    SEQ --> PROJ
    PROJ --> LSTM
    PROJ --> TRANS
    LSTM --> FUSION
    TRANS --> FUSION
    FUSION --> ATTN
    ATTN --> VP
    ATTN --> SEV
    ATTN --> DIM
    ATTN --> TTV

    VP --> EXTRACT
    SEV --> EXTRACT
    DIM --> EXTRACT
    TTV --> EXTRACT
    ATTN -.->|attention weights| EXTRACT
    SEQ -.->|raw sequences| EXTRACT
    EXTRACT --> XGB
    XGB --> THRESHOLD
    XGB --> SHAP

    THRESHOLD --> METRICS
    THRESHOLD --> NABSCORE
    THRESHOLD --> ALERT

    style DATA fill:#1a3a5c,stroke:#2980b9,color:#fff
    style OTLP fill:#1a3a3a,stroke:#1abc9c,color:#fff
    style FEATURE fill:#3a2a1a,stroke:#e67e22,color:#fff
    style NEURAL fill:#2a1a3a,stroke:#9b59b6,color:#fff
    style DUAL fill:#3a1a4a,stroke:#8e44ad,color:#fff
    style HEAD fill:#3a1a4a,stroke:#8e44ad,color:#fff
    style ENSEMBLE fill:#1a2a1a,stroke:#27ae60,color:#fff
    style EVAL fill:#3a1a1a,stroke:#e74c3c,color:#fff
    style AWS fill:#FF9900,stroke:#FF9900,color:#000
    style AZURE fill:#0078D4,stroke:#0078D4,color:#fff
    style GCP fill:#4285F4,stroke:#4285F4,color:#fff
    style NAB fill:#2c3e50,stroke:#ecf0f1,color:#fff
    style ALERT fill:#c0392b,stroke:#e74c3c,color:#fff
