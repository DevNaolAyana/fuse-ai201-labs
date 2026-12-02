# Module 6.9: Governance Plan & Audit Trail

## 1. Subgroup Evaluation

- **Overall Performance:** The XGBoost model achieved **84.21% Recall** (catching 80 out of 95 frauds) on the held-out test set.
- **Transaction Amount Subgroup Analysis (Unverified):** Detailed subgroup recall by transaction amount (e.g., low-value vs. high-value transactions) has **not yet been computed or verified** in the project's scripts or notebook. Automated subgroup evaluation should be added before production use.
- **Demographic Limitations Note:** We could not analyze performance by geographical region, age, or customer gender because the Kaggle ULB dataset is anonymized via PCA (`V1`–`V28`) and contains no demographic attributes.

## 2. Human Oversight

- **Decision Type:** The model is a _decision-support tool_, not an automated enforcement tool.
- **Approval:** A human fraud analyst must review any transaction flagged by the model before a customer's account is frozen or a transaction is declined.
- **High-Stakes Review:** Under the proposed governance policy, any flagged transaction over $5,000 requires approval from a Senior Analyst before action is taken.

## 3. Explanation on Request

- If a customer disputes a flagged transaction, the Fraud Analyst should provide a plain-language explanation within 2 business days.
- **Current Limitation:** Automated SHAP or local feature-attribution explanations are **planned** and not yet implemented in the API or Streamlit client; currently, `V1`–`V28` are anonymized PCA features.

## 4. Bias Monitoring

- **Planned Frequency:** Quarterly.
- **Planned Trigger:** If Recall for a specific transaction-amount subgroup drops more than 10 percentage points below the overall average once subgroup evaluation is implemented, the ML Engineer initiates a training data review and retraining.

## 5. Incident Response & Rollback

- **Notification:** Anyone who observes harmful behaviour (e.g., sudden spike in false positives or 500 errors) notifies the Project Lead / ML Engineer.
- **Authority:** The Project Lead / ML Engineer has authority to stop the API service (`docker stop fraud-api` or halt the web service).
- **Rollback:** Restore the previous verified model artifact (`models/fraud_detector_model.pkl` / `models/feature_scaler.pkl`) from Git commit history and restart the FastAPI service. Affected users are notified within 24 hours, and an incident report is filed within 3 days.

## 6. Model Retirement

- Under the target lifecycle policy, a model version is retired after a replacement model operates for 30 days without incident, with 2 weeks' notice and archival of the old model artifact and model card.

## 7. Audit Trail

Current prototype traceability works as follows:

1. The prediction log (`logs/predictions.db`) records `request_id`, `timestamp`, `input_features`, `fraud_prob`, `decision`, `model_version` (currently `"1.0.0"`), `latency_ms`, `status_code`, and `is_simulated`.
2. Training experiments are recorded locally in MLflow (`mlflow.db` and `mlruns/`), which logs each run's **Run ID**, hyperparameters, metrics, logged model artifact, and `mlflow.source.git.commit` tag linking back to Git code history.
3. **Current Gap:** An MLflow Model Registry (with registered model versions and a `champion` alias) is **not yet configured** (`registered_models` in `mlflow.db` is currently empty); versioned registry promotion and alias-based rollback are planned for production readiness.
