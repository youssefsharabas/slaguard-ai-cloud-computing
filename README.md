# SLAGuard-AI — Proactive Cloud SLA Violation Prediction

Course project for Cloud Computing (CIT610, 2nd Semester).

## Overview
SLAGuard-AI is a cross-cloud proactive SLA violation prediction pipeline combining a 47-type SMR ontology, a hybrid Bi-LSTM + Transformer multi-task neural engine, and an XGBoost ensemble risk scorer with SHAP interpretability, evaluated on the NAB AWS CloudWatch benchmark.

## Contents
- `src/` — Model implementation (`smr_ontology.py`, `bilstm_transformer.py`, `xgboost_ensemble.py`, `train_eval.py`)
- `data/` — NAB AWS CloudWatch telemetry CSVs and anomaly labels
- `models/` — Saved model artifacts
- `presentation_figures/` — Evaluation charts, confusion matrices, and summary tables
- `architecture.md` & `architecture.png` — System architecture diagram
- `SLA Guard Paper.docx` — Research paper
- `SLAGuard Presentation 2.pptx` & `SLA Guard Presentation.pptx` — Presentations
- `requirements.txt` — Python dependencies
