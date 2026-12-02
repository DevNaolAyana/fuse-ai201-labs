# Module 6.8: Retraining Workflow & Policy

## 1. Intended Trigger Strategy

The target lifecycle design uses a **Hybrid Trigger Strategy**:

- **Scheduled:** A standard retrain every 3 months (quarterly).
- **Drift-Based:** Trigger a retraining evaluation if `drift_detection.py` flags a KS Statistic p-value `< 0.05`.
- **Performance-Based:** Trigger a retrain if production PR-AUC falls below `0.75`.

## 2. Intended Acceptance Rules & Promotion Gates

Before a candidate model can be promoted to Staging, it must pass three automatic quality gates evaluated on the _same validation dataset_ as the champion:

1. **Absolute Floor:** The candidate must achieve an AUC of at least **0.75**.
2. **Regression Limit:** The candidate may not be worse than the champion by more than **0.02** (AUC).
3. **Critical Class Gate:** Because missing fraud is costly, the candidate must maintain a Fraud Recall of at least **0.80**.

## 3. Current Implementation Status (`retrain_pipeline.py`)

> [!WARNING]
> **Prototype Limitation:** The current `retrain_pipeline.py` script is an **incomplete prototype** and is **not production-ready**.

- In `retrain_pipeline.py`, data is validated and split, but the script **does not reproduce** the original `StandardScaler` (`Time`, `Amount`) and `SMOTE` class-balancing pipeline from `mlflow_tracking.py` and the training notebook. It also trains a fresh `LogisticRegression` instead of loading the saved XGBoost champion (`models/fraud_detector_model.pkl`).
- Because of the missing SMOTE balancing and scaling, the candidate model **currently fails the `MIN_RECALL = 0.80` quality gate** when run as-is.
- The strict quality gates (`MIN_AUC = 0.75`, `MAX_REGRESSION = 0.02`, `MIN_RECALL = 0.80`) are intentionally preserved and must **not** be weakened; instead, `retrain_pipeline.py` must be updated to include `StandardScaler`, `SMOTE`, and champion loading in future work.

## 4. Intended Human Approval & Rollback Plan

- **Human Approval:** Passing automated gates only marks a candidate as `APPROVED for Staging`. A human ML Engineer must manually review the MLflow experiment metrics and approve promotion to Production.
- **Fallback:** Retain the previous verified model artifacts (`models/fraud_detector_model.pkl` and `models/feature_scaler.pkl`) in version control (and a future MLflow Model Registry, which is not yet populated in `mlflow.db`).
- **Rollback Trigger & Procedure:** If a newly deployed model causes a >5% false-positive spike in the first 24 hours or doubles latency, restore the previous verified model artifacts/environment configuration (`MODEL_PATH`, `SCALER_PATH`) and restart the FastAPI service.
