# Capstone Retrospective
**Project:** Credit Card Fraud Detection (Group 16)  
**Course:** FUSE AI-201 | Module 6: AI Deployment, Monitoring, Support & Maintenance  

## Achievements
- **Model Performance:** An XGBoost classifier trained with SMOTE and leak-free `StandardScaler` preprocessing achieved **84.21% fraud recall** (catching 80 of 95 test frauds), **0.7870 PR-AUC**, and **0.9751 ROC-AUC**, cutting false positives from 1,482 (Logistic Regression) to **219** (85.2% reduction).
- **Hardened & Containerized API:** Built a FastAPI inference service (`api/main.py`) with configurable `settings.threshold`, `ge=0` input validation on `Time` and `Amount`, and working-directory-independent artifact resolution. Automated testing expanded from 4 baseline tests to **8/8 passing `pytest` tests**. Packaged the service into an optimized CPU-only Docker image (`fraud-detection-api:module6-final`, `python:3.13-slim`, `xgboost-cpu==3.4.1`, 699 MB vs. 3.36 GB previously) and verified all endpoints plus `THRESHOLD=0.9999` behavior in isolated containers.
- **Monitoring & Governance Foundations:** Connected a decoupled Streamlit client (`demo/streamlit_app.py`), implemented MLflow experiment tracking (`mlflow.db`, 2 runs), SQLite prediction logging, a monitoring dashboard, KS-test drift detection (`KS = 0.2395`, `p = 0.0000` on simulated drift), and formal data/governance policies.

## Challenges
- **Preventing Data Leakage & Uncalibrated Scores:** Scaling `Time` and `Amount` before splitting initially inflated metrics; isolating `StandardScaler` and SMOTE strictly to training data resolved this, though SMOTE leaves probability outputs uncalibrated (requiring ranking-score framing).
- **API & Docker Hardening Issues Resolved:** Earlier iterations hardcoded `0.5` instead of using `settings.threshold`, lacked non-negative bounds on `Time` and `Amount`, failed when launched outside the assignment directory, and pulled a 336.6 MB CUDA wheel (`nvidia_nccl_cu12`) into `python:3.11-slim`. Updating `api/main.py` and switching the Docker runtime to `python:3.13-slim` with `xgboost-cpu==3.4.1` resolved these issues.

## Lessons Learned
- Modeling is only a small fraction of an AI system; dependency isolation, input validation, path resilience, logging, drift monitoring, and transparent documentation require equal rigor.
- Separating original 2013 data, SMOTE training samples, simulated monitoring logs (`864`), and real API test records (`3` local, `11` Docker) prevents misleading claims.

## Limitations
- Trained on anonymized 2013 European cardholder data (`Time`, `V1`–`V28`, `Amount`), limiting generalization to modern payment rails and preventing demographic bias checks.
- Cloud deployment (Render) was documented rather than executed; default Docker SQLite logs (`logs/predictions.db`) remain ephemeral without a host volume mount.
- `demo/streamlit_app.py` defaults `V1`–`V28` to `0.0`, `mlflow.db` has no models registered in the MLflow Model Registry, and `retrain_pipeline.py` still fails its quality gate because it omits scaling and SMOTE.

## Planned Improvements
- Align `retrain_pipeline.py` with the `StandardScaler` + `SMOTE` pipeline and evaluate against the saved XGBoost champion.
- Add persistent volume/database storage for API logs, deploy the CPU-only container to Render, register versioned models in MLflow, and add PCA presets to `demo/streamlit_app.py`.
