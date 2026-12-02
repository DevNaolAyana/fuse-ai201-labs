# Capstone Retrospective
**Project:** Credit Card Fraud Detection (Group 16)  
**Course:** FUSE AI-201 | Module 6: AI Deployment, Monitoring, Support & Maintenance  

## Achievements
- **Model Performance:** An XGBoost classifier trained with SMOTE and leak-free `StandardScaler` preprocessing achieved **84.21% fraud recall** (catching 80 of 95 test frauds), **0.7870 PR-AUC**, and **0.9751 ROC-AUC**, cutting false positives from 1,482 (Logistic Regression) to **219** (85.2% reduction).
- **Decoupled Deployment & Evidence:** Built a containerized FastAPI inference service (`fraud-detection-api` / `fraud-api`), verified 4/4 automated API tests (`pytest`), connected a separate Streamlit API client (`demo/streamlit_app.py`), and logged 11 live Docker API calls (`is_simulated=0`, HTTP 200).
- **Monitoring & Governance Foundations:** Implemented MLflow experiment tracking (`mlflow.db`), SQLite prediction logging, a monitoring dashboard, KS-test drift detection (flagging simulated drift with `KS = 0.2395`, `p = 0.0000`), and formal data/governance policies.

## Challenges
- **Preventing Data Leakage:** Scaling `Time` and `Amount` before the train/test split initially inflated metrics; isolating `StandardScaler` and SMOTE strictly to the training split was essential for valid evaluation.
- **Extreme Class Imbalance & Uncalibrated Scores:** With ~0.17% fraud prevalence, SMOTE improves recall but leaves probability outputs uncalibrated, requiring careful decision-support framing.
- **Environment & Path Consistency:** Relative path assumptions in scripts and missing volume persistence in Docker highlighted the gap between notebook prototypes and production services.

## Lessons Learned
- Modeling is only a small fraction of an AI system; reproducible packaging, API validation, logging, drift monitoring, and transparent documentation require equal engineering rigor.
- Clearly separating real historical data, SMOTE training samples, and simulated monitoring logs prevents misleading operational claims.

## Limitations
- Trained on anonymized 2013 European cardholder data (`Time`, `V1`–`V28`, `Amount`), limiting direct generalization to modern or regional payment rails and preventing demographic bias checks.
- Cloud deployment (Render) was documented rather than executed; local Docker SQLite logs (`logs/predictions.db`) are ephemeral without a host volume mount.
- `demo/streamlit_app.py` defaults `V1`–`V28` to `0.0`, `api/main.py` hardcodes threshold `0.5` instead of reading `settings.threshold`, `mlflow.db` has no Model Registry models registered, and `retrain_pipeline.py` currently fails its quality gate because it omits scaling and SMOTE.

## Planned Improvements
- Align `retrain_pipeline.py` with the `StandardScaler` + `SMOTE` pipeline and evaluate against the saved XGBoost champion.
- Wire `settings.threshold` and `ge=0` bounds into `api/main.py`, add a persistent volume/database for logs, and deploy the container to Render.
- Register versioned models in MLflow, add PCA presets to `demo/streamlit_app.py`, and expand automated CI tests.
