# Credit Card Fraud Detection: AI Deployment, Monitoring, Support & Maintenance
**FUSE AI-201 | Module 6 Capstone Project | Group 16**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66.0-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2.svg)](https://mlflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-PR--AUC%200.7870-orange.svg)](https://xgboost.readthedocs.io/)

---

## 1. Project Overview & Problem Statement

Credit card fraud represents an acute challenge in digital financial systems. Modern payment processors handle millions of transactions daily, but fraudulent activity is extremely rare (under **0.17%** prevalence). This extreme class imbalance creates a severe operational trade-off:
- **Missed Fraud (False Negatives):** Directly inflicts financial loss, liability, and regulatory penalties.
- **Excessive False Alarms (False Positives):** Overwhelms fraud analysts with alert fatigue, drives up operational review costs, and creates friction for legitimate customers whose cards are unnecessarily flagged.

### Purpose of this System
This project delivers an end-to-end machine learning prototype engineered for **real-time decision support**. The system generates **uncalibrated model risk scores** (ranking scores in `[0, 1]`, not calibrated probabilities) and recommended triage actions to prioritize transactions in investigator queues.

> [!IMPORTANT]
> **Decision Support Boundary:** This system is explicitly designed to assist human fraud analysts. It is **not** authorized to unilaterally cancel cardholder accounts, deny credit, or freeze funds without human review.

---

## 2. Project Objectives & Architecture

### Key Objectives
1. **Model Optimization:** Outperform a linear baseline by capturing complex non-linear feature interactions using **XGBoost** paired with **SMOTE** class balancing.
2. **Microservice Deployment:** Serve predictions in real time via a **FastAPI** REST backend.
3. **Decoupled User Interfaces:** Provide a simplified analyst-facing **Streamlit** API client (`demo/streamlit_app.py`) for single-transaction screening (using transaction `Amount` and `Time`, with `V1`–`V28` defaulted to `0.0`), plus a dedicated **Streamlit Monitoring Dashboard** (`monitoring_dashboard.py`).
4. **Containerization:** Package the prediction microservice into a single-stage CPU-only **Docker** container (`fraud-detection-api:module6-final`, `python:3.13-slim`, `xgboost-cpu==3.4.1`).
5. **Experiment Tracking:** Log model architectures, parameters, metrics, and model artifacts using **MLflow** experiment tracking.
6. **Production Governance & Monitoring:** Log inference requests into SQLite, run statistical drift detection (**Kolmogorov-Smirnov test**), define promotion gates in a **retraining policy** (with a prototype `retrain_pipeline.py` script), and document audit trail traceability.

### System Architecture Diagram

```mermaid
flowchart TD
    subgraph Data & Training Pipeline
        A["Kaggle European Dataset (283,726 clean rows)"] --> B["StandardScaler (Time & Amount)"]
        B --> C["SMOTE Balancing (Training set only)"]
        C --> D["XGBoost Classifier (100 trees, depth 5)"]
        D --> E["Serialized Artifacts: models/*.pkl"]
        D --> F["MLflow Experiment Tracking (mlflow.db & mlruns/)"]
    end

    subgraph Containerized Microservice (Docker)
        E --> G["FastAPI Inference Engine (api/main.py:8000)"]
        H["Pydantic Schema Validation"] --> G
        G --> I["SQLite Prediction Logger (logs/predictions.db)"]
    end

    subgraph Client Applications
        G <--"HTTP POST /predict"--> J["Streamlit Analyst Client (demo/streamlit_app.py:8501)"]
        G <--"HTTP GET /health"--> K["Automated Test Suite (pytest tests/test_api.py)"]
        I <--"Read Predictions"--> L["Streamlit Monitoring Dashboard (monitoring_dashboard.py:8502)"]
        I <--"Reference vs Current"--> M["Drift Detection Engine (drift_detection.py)"]
    end

    subgraph MLOps & Governance
        M --"KS Alert (p < 0.05)"--> N["Retraining Policy (RETRAINING_POLICY.md)"]
        N --> O["Prototype Retrain Script (retrain_pipeline.py)"]
        O --> P["Intended Staging Gate (Min AUC 0.75, Recall >= 0.80 — prototype currently fails gate)"]
    end
```

---

## 3. Technologies & Dependencies

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3.13 (3.13.5 local / 3.13.18 Docker) | Core development and container runtime environment |
| **Model Framework** | XGBoost 3.4.1 (`xgboost-cpu==3.4.1` in Docker) | Extreme Gradient Boosted decision tree classifier |
| **ML & Preprocessing** | scikit-learn 1.9.0, imbalanced-learn 0.14.2 | `StandardScaler`, train/test splitting, SMOTE oversampling |
| **Serialization** | Joblib 1.5.3 | Serialized model and scaler binary artifact persistence |
| **API Backend** | FastAPI 0.162.0, Uvicorn 0.54.0 | Asynchronous RESTful prediction microservice |
| **Data Validation** | Pydantic 2.14.2, pydantic-settings 2.16.2 | Request payload validation and environment configuration |
| **Frontend Clients** | Streamlit 1.66.0, Requests 2.34.2 | Interactive analyst GUI and operational monitoring dashboard |
| **Experiment Tracking** | MLflow 2.24.0 | Local experiment tracking for parameters, metrics, and logged model artifacts |
| **Testing** | Pytest 9.2.0, Starlette TestClient, HTTPX | Automated unit and integration testing |
| **Database & Logging** | SQLite3, Pandas 3.0.3, NumPy 2.4.6 | Inference logging, latency tracking, and query aggregation |
| **Statistical Drift** | SciPy 1.18.0 (KS Test), Plotly Express 7.1.0 | Distribution shift testing and dashboard visual analytics |
| **Containerization** | Docker Engine 29.9.3, Docker Desktop | Microservice container packaging and local orchestration |

---

## 4. Project Directory Structure

```
assignments/assignment-6-module-6/
├── .dockerignore                            # Excludes data/, logs/, .env, notebooks, caches from Docker context
├── .env.example                             # Environment variable template for paths and thresholds
├── Dockerfile                               # Single-stage CPU-only API container (python:3.13-slim, xgboost-cpu==3.4.1)
├── requirements.txt                         # Full Python dependencies for local dev, training, notebooks, monitoring, Streamlit & tests
├── mlflow.db                                # SQLite tracking database storing MLflow runs and evaluation metrics
├── api/
│   ├── __init__.py
│   ├── config.py                            # Pydantic BaseSettings loading configuration from environment
│   ├── logging_db.py                        # SQLite prediction logger (request IDs, latency, simulation tags)
│   └── main.py                              # FastAPI application endpoints (/, /health, /predict)
├── app/
│   ├── app.py                               # Preserved Module 5 monolithic Streamlit prototype
│   └── APPLICATION_SOURCE_REQUIRED.txt
├── data/
│   ├── creditcard.csv                       # [Git-ignored] Raw 150.8 MB dataset (284,807 rows)
│   └── DATASET_INSTRUCTIONS.txt             # Kaggle download instructions and placement guidelines
├── demo/
│   ├── requirements.txt                     # Lightweight dependencies for Streamlit frontend (streamlit, requests)
│   └── streamlit_app.py                     # Module 6 decoupled Streamlit client (Amount & Time inputs; V1-V28 defaulted to 0.0)
├── evidence/
│   ├── 01-streamlit-prediction.png          # Screenshot: Streamlit frontend risk score and analyst decision
│   ├── 02-api-health.png                    # Screenshot: FastAPI /health JSON response in browser
│   ├── 03-api-documentation.png             # Screenshot: Interactive Swagger OpenAPI documentation (/docs)
│   ├── 04-docker-container.png              # Screenshot: CLI docker ps output for fraud-api on port 8000
│   ├── 05-api-tests.png                     # Screenshot: Pytest execution showing baseline 4 passed unit tests
│   ├── 06-monitoring-dashboard.png          # Screenshot: Monitoring dashboard (864 simulated + 3 real local test records)
│   ├── 07-drift-detection.png               # Screenshot: Drift detection CLI output (KS 0.2395, p = 0.0000)
│   ├── 08-mlflow-experiments.png            # Screenshot: MLflow UI showing both logged experiment runs and metrics
│   ├── 09-docker-final-verification.png     # Screenshot: Swagger UI & live /health (200) on fraud-detection-api:module6-final (port 8001)
│   └── docker_api_test_predictions.db       # Verification database with 11 real Docker API test records (is_simulated = 0)
├── logs/
│   └── predictions.db                       # SQLite DB with 864 simulated monitoring records (is_simulated = 1) and 3 real local test API records (is_simulated = 0)
├── mlruns/                                  # Local file store for MLflow artifacts and run outputs
├── models/
│   ├── feature_scaler.pkl                   # Fitted StandardScaler binary for Time and Amount
│   ├── fraud_detector_model.pkl             # Trained XGBoost classifier binary (100 trees, depth 5)
│   └── MODEL_ARTIFACTS_REQUIRED.txt
├── supporting_files/
│   └── FINAL_SUBMISSION_CHECKLIST.txt       # Project checklist and verification status
├── tests/
│   └── test_api.py                          # Automated test suite (8 tests: validation, threshold, paths, health)
├── API_DOCUMENTATION.md                     # REST API schemas, data dictionaries, and boundary definitions
├── DATA_STATEMENT.md                        # Formal statement on historical data vs. simulated drift records
├── DEPLOYMENT_PLAN.md                       # Render cloud deployment, cold-start mitigation, and rollback strategy
├── DOCKER_EXPLANATION.md                    # Containerization architecture and deployment commands
├── DRIFT_ANALYSIS.md                        # Two-sample KS test drift report and operational alert rules
├── drift_detection.py                       # Automated Kolmogorov-Smirnov prediction drift detection script
├── governance_plan.md                       # Subgroup evaluation, human oversight, incident response & audit trail
├── Group16_Fraud_Detection_Implementation.ipynb # Executed Module 5 Jupyter notebook
├── Group16_Fraud_Detection_Project_Report.docx  # Module 5 written implementation report
├── mlflow_tracking.py                       # Standalone script reproducing MLflow experiment tracking
├── model_card.md                            # Comprehensive production Model Card (v1.0.0)
├── monitoring_dashboard.py                  # Streamlit monitoring dashboard visualizer (daily volume & drift)
├── MONITORING_POLICY.md                     # Monitoring rules, privacy policies, and alert levels
├── README.md                                # Project portfolio and operations manual (this document)
├── RETRAINING_POLICY.md                     # Hybrid retraining trigger policy, promotion gates & prototype status
├── retrain_pipeline.py                      # Prototype retraining script (currently fails quality gate; needs SMOTE/scaling)
├── RETROSPECTIVE.md                         # 1-page project retrospective (achievements, challenges, lessons, limitations)
└── simulate_logs.py                         # Generates 15 days of synthetic transaction traffic with injected drift
```

---

## 5. Dataset Description & Download Instructions

### Dataset Provenance & Scope
- **Source:** *Credit Card Fraud Detection* dataset published by **Worldline** and the **Machine Learning Group (MLG) at Université Libre de Bruxelles (ULB)** on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
- **Timeframe:** 2 days of credit card transactions made by European cardholders in **September 2013**.
- **Volume:** 284,807 transactions with 492 fraud cases (0.172% prevalence).
- **Features:** 30 numerical input features:
  - `Time`: Seconds elapsed from the first transaction in the dataset.
  - `V1`–`V28`: Anonymized orthogonal numerical features obtained via Principal Component Analysis (PCA) to preserve cardholder confidentiality.
  - `Amount`: Monetary transaction amount in EUR/USD.
  - `Class`: Target variable (`0` = Legitimate, `1` = Fraudulent).

### Preprocessing Applied
1. **Deduplication:** An audit identified and removed **1,081 exact duplicate records**, yielding **283,726 unique rows** (473 fraud cases).
2. **Stratified Holdout Split:** 80% training partition (226,980 rows; 378 frauds) and 20% test partition (56,746 rows; 95 frauds).
3. **Feature Scaling:** `StandardScaler` fitted strictly on `X_train` (`Time` and `Amount`) to eliminate data leakage.
4. **Class Balancing:** SMOTE applied strictly to the training partition to balance fraud cases to a 1:1 ratio.

### Download & Placement Instructions
Because the raw CSV is ~150.8 MB, it is excluded from Git and Docker tracking per [.gitignore](../../.gitignore) and [.dockerignore](.dockerignore).

1. Download `creditcard.csv` directly from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Place the unzipped file into the `data/` directory:
   ```
   assignments/assignment-6-module-6/data/creditcard.csv
   ```
3. Verify file presence per [data/DATASET_INSTRUCTIONS.txt](data/DATASET_INSTRUCTIONS.txt).

---

## 6. Model Details & Evaluation Results

### Model Architecture
- **Classifier:** `xgboost.sklearn.XGBClassifier`
- **Hyperparameters:** `n_estimators=100`, `max_depth=5`, `learning_rate=0.1`, `subsample=1.0`, `colsample_bytree=1.0`, `eval_metric='aucpr'`, `random_state=42`.
- **Pre-scaling:** `StandardScaler` fitted on `Time` and `Amount`.

### Held-Out Evaluation Results (56,746 Test Transactions; 95 True Frauds)
Evaluated on the independent 20% held-out test fold and tracked via local MLflow experiment runs in [mlflow.db](mlflow.db):

| Evaluation Metric | Baseline (Logistic Regression) | Final Model (XGBoost) | Proposal Target | Outcome Analysis |
| :--- | :---: | :---: | :---: | :--- |
| **Recall (Fraud)** | 87.37% (83 / 95) | **84.21% (80 / 95)** | $\ge$ 80.0% | **Target Met: Catches 80 of 95 frauds** |
| **Precision** | 5.30% | **26.76%** | $\ge$ 50.0% | **5.0x Improvement** over baseline |
| **F1-Score** | 0.1000 | **0.4061** | $\ge$ 0.60 | **4.0x Improvement** over baseline |
| **PR-AUC (Primary Metric)** | 0.6769 | **0.7870** | > Baseline | **+0.1101 Improvement** |
| **ROC-AUC** | 0.9619 | **0.9751** | > 0.95 | **Strong discrimination power** |
| **False Positives (FP)** | 1,482 | **219** | Minimize | **85.2% reduction in false alarms (-1,263 alerts)** |
| **False Positive Rate (FPR)** | 2.62% | **0.39%** | < 1.0% | **Sub-1% operational benchmark achieved** |
| **False Negatives (FN)** | 12 | **15** | Minimize | Only 15 fraud cases missed |

For full details, assumptions, and failure modes, see [model_card.md](model_card.md).

---

## 7. How to Install Dependencies & Run the FastAPI Backend

### Prerequisites
- Python 3.11 or higher
- PowerShell, Bash, or Command Prompt

### Step 1: Navigate to the assignment directory
```bash
cd assignments/assignment-6-module-6
```

### Step 2: Create and activate a virtual environment
```bash
# Windows PowerShell:
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux / macOS:
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the FastAPI backend
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

> [!NOTE]
> **Working Directory & Path Resolution:** `api/main.py` resolves `MODEL_PATH` and `SCALER_PATH` dynamically relative to the assignment root (`BASE_DIR`), so model and scaler artifacts load correctly whether launched from `assignments/assignment-6-module-6`, the repository root, or the Docker working directory (`/app`). Launching from `assignments/assignment-6-module-6` is still recommended so `.env` and `logs/predictions.db` resolve inside the assignment folder.

---

## 8. How to Run the Separate Streamlit Frontend

With the FastAPI server running on `http://localhost:8000`, launch the decoupled client application in a separate terminal:

### 1. Run the Module 6 Decoupled Client
```bash
cd assignments/assignment-6-module-6
streamlit run demo/streamlit_app.py --server.port 8501
```
- Open your browser at `http://localhost:8501`.
- Enter the **Transaction Amount ($)** and **Time (Seconds)** in the sidebar (note: the 28 anonymized PCA features `V1`–`V28` are automatically set to `0.0` in this simplified API client; use Swagger UI at `http://localhost:8000/docs` or the preserved Module 5 app `app/app.py` to test full custom PCA vectors).
- Click **"Analyze Transaction"**. The client sends an HTTP `POST` request to `http://localhost:8000/predict` and displays the uncalibrated risk score, suggested decision (`Fraud` / `Legitimate`), and decision-support notice.

### 2. Run the Monitoring Dashboard
```bash
streamlit run monitoring_dashboard.py --server.port 8502
```
- Reads `logs/predictions.db` (currently **867 total records**: **864 simulated monitoring records** with `is_simulated = 1` and **3 real local API test records** with `is_simulated = 0`, displayed with a simulated-data warning banner so the logs are not mistaken for live production traffic).
- Displays total logged requests, average inference latency (`35.6 ms`), flagged rate (`21.2%`), average risk score (`0.37`), daily volume, and predicted score trends over time.

### 3. Preserved Module 5 Monolithic Prototype
The original prototype developed in Module 5 (which loads the model locally and includes quick presets and batch CSV evaluation) remains preserved for comparison:
```bash
streamlit run app/app.py
```

---

## 9. How to Build & Run the Docker API

The FastAPI service is packaged using the optimized single-stage CPU-only [Dockerfile](Dockerfile).

### CPU-Only Container Configuration
- **Base Image:** `python:3.13-slim` (matching the local Python 3.13 environment and required by `xgboost-cpu==3.4.1`).
- **System Dependency:** `libgomp1` (OpenMP runtime for XGBoost).
- **Minimal API Runtime Dependencies:** `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings==2.16.2`, `joblib`, `numpy`, `pandas`, `scikit-learn==1.9.0`, and `xgboost-cpu==3.4.1`—avoiding the 336.6 MB `nvidia_nccl_cu12` CUDA wheel and shrinking the image from **3.36 GB** (`fraud-detection-api:latest`) to **699 MB** (`fraud-detection-api:module6-final`).
- **Local `requirements.txt` Preserved:** The full [requirements.txt](requirements.txt) remains completely unchanged for local development, model training, notebooks, Streamlit apps, monitoring, and `pytest`.

### Build & Run the Docker Image
From the `assignments/assignment-6-module-6` directory:
```bash
# Build final CPU-only image
docker build -t fraud-detection-api:module6-final .

# Run container (example on port 8000, or 8001:8000 for isolated verification)
docker run -d --name fraud-api -p 8000:8000 fraud-detection-api:module6-final
```

*(Note: The original baseline image `fraud-detection-api:latest` and container `fraud-api` from initial Module 6 testing remain preserved.)*

### Verify Container Health
```bash
curl http://localhost:8000/health
```
Expected response:
```json
{
  "status": "healthy",
  "model_path": "models/fraud_detector_model.pkl",
  "scaler_path": "models/feature_scaler.pkl"
}
```

### Verified Final Docker Build & Endpoint Results (`fraud-detection-api:module6-final`)
Tested against isolated container `fraud-api-final-check` (`localhost:8001->8000`) and a temporary threshold container (`localhost:8002->8000`, `-e THRESHOLD=0.9999`):
- **Image Build (`fraud-detection-api:module6-final`):** Succeeded (`699 MB` disk usage / `159 MB` content size).
- **`GET /health`:** HTTP `200` (`status: "healthy"`, `model_path` & `scaler_path` resolved).
- **`GET /docs`:** HTTP `200` (Swagger UI accessible).
- **Valid `POST /predict` (`GOOD_PAYLOAD`, default threshold `0.5`):** HTTP `200` (`{"fraud_probability": 0.9981, "decision": "Fraud"}`).
- **Negative `Time` (`-1.0`) & Negative `Amount` (`-10.5`):** Both rejected with HTTP `422`.
- **Configurable Threshold Test (`THRESHOLD=0.9999`):** Passed — `POST /predict` returned HTTP `200` with `{"fraud_probability": 0.9981, "decision": "Legitimate"}`.

### View Container Logs
```bash
docker logs -f fraud-api
```

### Stop and Remove the Container
```bash
docker stop fraud-api
docker rm fraud-api
```

> [!WARNING]
> **Persistence Limitation:** The container currently writes inference logs to an internal SQLite file (`logs/predictions.db`). Because no persistent host volume mount is attached by default, stopping and removing the container resets container-internal logs. For persistence in production, mount a host directory using `-v ${PWD}/logs:/app/logs`.

---

## 10. API Endpoints

The API is documented via interactive OpenAPI schemas. When the API is running, visit:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc UI:** `http://localhost:8000/redoc`

| Method | Endpoint | Description | Sample Request / Parameters | Sample Response |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | Root service health check | None | `{"service": "...", "status": "online", "model_loaded": true, "scaler_loaded": true}` |
| `GET` | `/health` | Deep health check | None | `{"status": "healthy", "model_path": "...", "scaler_path": "..."}` |
| `POST` | `/predict` | Real-time transaction inference (enforces `Time >= 0`, `Amount >= 0`, and configurable `settings.threshold`, default `0.5`) | JSON with 30 features: `Time`, `V1`–`V28`, `Amount` | `{"fraud_probability": 0.8421, "decision": "Fraud"}` |

For schema definitions and limits, see [API_DOCUMENTATION.md](API_DOCUMENTATION.md).

---

## 11. How to Run the API Tests

The automated test suite in [tests/test_api.py](tests/test_api.py) validates health endpoints, schema validation (including non-negative `Time` and `Amount`), configurable `settings.threshold` decisions, artifact path resolution, and HTTP 422 error handling. Test logs are isolated to a temporary SQLite path via `LOG_DB_PATH` so existing monitoring and evidence databases are not modified.

### Run Tests Command
From the assignment directory:
```bash
python -m pytest tests/test_api.py -v
```

### Test Results Summary
- **Tests Executed:** 8 unit tests
  - `test_health`: Verifies HTTP 200 and healthy status.
  - `test_valid_prediction`: Verifies valid payload inference, JSON structure, and score range $[0, 1]$.
  - `test_missing_field`: Verifies HTTP 422 Unprocessable Entity when required features are omitted.
  - `test_invalid_type`: Verifies HTTP 422 when non-numeric types are provided.
  - `test_negative_time`: Verifies HTTP 422 rejection when `Time < 0`.
  - `test_negative_amount`: Verifies HTTP 422 rejection when `Amount < 0`.
  - `test_configured_threshold`: Verifies predictions dynamically follow `settings.threshold` (both high and low thresholds).
  - `test_artifact_path_resolution`: Verifies model and scaler paths resolve cleanly from another working directory (such as the repository root).
- **Outcome:** **8 passed in 13.19s** (Exit code `0`).
- **Warnings:** 4 non-blocking deprecation warnings (`StarletteDeprecationWarning` for httpx testclient, class-based `Config` in Pydantic, and FastAPI `@app.on_event`).

---

## 12. Testing Evidence & Artifacts

All operational and testing evidence has been collected in the [evidence/](evidence/) directory:

1. **Streamlit Frontend Inference:** [01-streamlit-prediction.png](evidence/01-streamlit-prediction.png) — Confirms the decoupled UI communicating with the backend to score a transaction.
2. **API Health Endpoint:** [02-api-health.png](evidence/02-api-health.png) — Shows the browser JSON response for `/health`.
3. **Swagger OpenAPI Documentation:** [03-api-documentation.png](evidence/03-api-documentation.png) — Shows interactive API endpoint documentation at `/docs`.
4. **Docker Container Execution:** [04-docker-container.png](evidence/04-docker-container.png) — Terminal screenshot of CLI `docker ps` output verifying container `fraud-api` (`fraud-detection-api`) running on port `8000`.
5. **Pytest Execution (Baseline Capture):** [05-api-tests.png](evidence/05-api-tests.png) — Terminal screenshot of the baseline 4-test `pytest` run prior to expanding the suite to 8 passing tests.
6. **Live Docker Inferences Database:** [docker_api_test_predictions.db](evidence/docker_api_test_predictions.db) — Extracted SQLite database containing 11 real Docker API test records (`is_simulated = 0`, HTTP 200).
7. **Monitoring Dashboard:** [06-monitoring-dashboard.png](evidence/06-monitoring-dashboard.png) — Live Streamlit dashboard (`monitoring_dashboard.py`) showing 867 logged requests (**864 simulated** + **3 real local API test** records), `35.6 ms` average latency, `21.2%` flagged rate, `0.37` average risk score, daily charts, and the simulated-data warning banner.
8. **Drift Detection Output:** [07-drift-detection.png](evidence/07-drift-detection.png) — Terminal screenshot of `python drift_detection.py` showing `Reference size: 604 rows`, `Current size: 260 rows`, `KS Statistic: 0.2395`, `P-value: 0.0000`, and the drift alert.
9. **MLflow Experiment Tracking:** [08-mlflow-experiments.png](evidence/08-mlflow-experiments.png) — MLflow UI (`Fraud Detection Experiments`) displaying both logged runs (`Logistic_Regression_Baseline` and `XGBoost_Classifier_Improved`) with `f1_score`, `pr_auc`, `precision`, `recall`, and `roc_auc`.
10. **Final CPU-Only Docker API Verification:** [09-docker-final-verification.png](evidence/09-docker-final-verification.png) — Swagger UI (`http://localhost:8001/docs`) running on `fraud-detection-api:module6-final` (`fraud-api-final-check`), showing all endpoints and a live HTTP `200` `/health` response.

---

## 13. Monitoring, Drift Detection, Logging & Retraining

### Prediction Logging & Database Breakdown
Every prediction processed by `POST /predict` is logged automatically into `logs/predictions.db` via [api/logging_db.py](api/logging_db.py). Logged fields include `request_id`, `timestamp`, `input_features`, `fraud_prob`, `decision`, `model_version`, `latency_ms`, `status_code`, and `is_simulated`.

- **`logs/predictions.db`:** Contains **864 simulated monitoring records** (`is_simulated = 1`) and **3 real local test API records** (`is_simulated = 0`).
- **[evidence/docker_api_test_predictions.db](evidence/docker_api_test_predictions.db):** Contains **11 real Docker API test records** (`is_simulated = 0`, all returning HTTP 200) captured during containerized API testing.

### Simulated Production Traffic
The **864 simulated monitoring records** (`is_simulated = 1`) in `logs/predictions.db` were generated by [simulate_logs.py](simulate_logs.py) spanning 15 synthetic days. A deliberate probability elevation was injected in the final 6 days to test drift alert mechanisms.

### Drift Detection (Kolmogorov-Smirnov Test)
Run the automated drift detector:
```bash
python drift_detection.py
```
- **Method:** Splits simulated logged transactions (`is_simulated = 1`) chronologically into **Reference: 604 rows** (older 70% baseline) and **Current: 260 rows** (recent 30%).
- **Test:** Two-sample Kolmogorov-Smirnov test on predicted fraud risk scores.
- **Observed Result:** KS Statistic = **0.2395**, P-value $\approx$ **0.0000** ($p < 0.05$).
- **Trigger:** Correctly triggers high-priority operational alert: *"Significant drift detected! The distribution of fraud probabilities has changed."*
- Full policy: [DRIFT_ANALYSIS.md](DRIFT_ANALYSIS.md).

### Retraining Policy & Prototype Pipeline Status
Per [RETRAINING_POLICY.md](RETRAINING_POLICY.md), the intended retraining workflow defines 3 automated quality gates evaluated on the same validation fold before any candidate model can be promoted to Staging:
1. **Absolute Floor:** Validation AUC $\ge 0.75$.
2. **Regression Limit:** Validation AUC may not fall below the current champion by $> 0.02$.
3. **Critical Class Gate:** Fraud class recall must remain $\ge 0.80$.

> [!NOTE]
> **Prototype Status (`retrain_pipeline.py`):** `retrain_pipeline.py` is a prototype script that currently **fails its quality gate** (`MIN_RECALL = 0.80`). Unlike the original training pipeline in `mlflow_tracking.py` and the notebook, `retrain_pipeline.py` does not yet apply `StandardScaler` (`Time`, `Amount`) or `SMOTE` class balancing, and trains a fresh `LogisticRegression` instead of loading the saved XGBoost champion. Automated retraining requires preprocessing alignment in future work and is not claimed as production-ready.

---

## 14. Deployment Approach & Prototype Limitations

### Deployment Approach
As documented in [DEPLOYMENT_PLAN.md](DEPLOYMENT_PLAN.md), the system is architected for containerized cloud deployment (e.g., Render Web Services). Environment variables (`MODEL_PATH`, `SCALER_PATH`, `THRESHOLD`) are defined in `.env.example`, loaded by `api/config.py`, and applied by `api/main.py` (public cloud deployment to Render has not yet been executed).

### Prototype Limitations
1. **Database Persistence:** In this prototype, SQLite is used for lightweight logging. Production deployments should transition to PostgreSQL or TimescaleDB.
2. **Docker Storage:** The local Docker container does not have a host volume mount configured by default, so container-internal SQLite logs are ephemeral.
3. **Cold Starts:** On free-tier cloud platforms (e.g., Render), inactive containers spin down after 15 minutes, requiring ~50 seconds to warm up on first request.
4. **Historical Scope:** Model was trained on European cardholder transactions from 2013; geographic and temporal domain shifts require fine-tuning before deployment in other payment ecosystems.

---

## 15. Data Statement & Responsible AI

### Data Statement Summary
As formally stated in [DATA_STATEMENT.md](DATA_STATEMENT.md):
- The training and evaluation data is historical, anonymized benchmark data from 2013 (ULB / Worldline).
- Synthetic minority samples generated by SMOTE were restricted entirely to the training set.
- The **864 simulated monitoring records** (`is_simulated = 1`) in `logs/predictions.db` are synthetic records generated to test drift monitoring (separate from the **3 real local test API records** with `is_simulated = 0` and the **11 real Docker API test records** in `evidence/docker_api_test_predictions.db`); they are **not** real customer transactions.

### Responsible Use & Governance
- **Human Oversight:** Any flagged transaction exceeding **$5,000** requires mandatory Senior Analyst approval per [governance_plan.md](governance_plan.md).
- **Explanation on Request:** Under the governance policy, customers may request explanations of flagged transactions within 2 business days (automated feature attribution such as SHAP is planned for future implementation).
- **Privacy Preservation:** No Personally Identifiable Information (PII) such as customer names, card numbers, or CVVs are stored in log files or repositories.
- **Retrospective:** Key achievements, challenges, lessons learned, limitations, and planned improvements are detailed in [RETROSPECTIVE.md](RETROSPECTIVE.md).

---

## 16. Group Members & Contributions

### Verified Module 5 Project Contributions
Documented in the official Module 5 project report (`Group16_Fraud_Detection_Project_Report.docx`):

- **Naol Melaku Ayana:** Implementation Notebook, Streamlit Web Application, README documentation.
- **Naod Mekonnen:** Model Training, Evaluation, and Metric Analysis.
- **Jerusalem Mulat Mekonnen:** Project Report Drafting, Data Preparation.
- **Mahteme Girma Mengistu (Mati):** Prototype Testing, Input Validation.
- **Habtamu Miessalie Melaku:** Prototype Testing, Edge Case Verification.

### Module 6 Contributions & Verification Status
- **Verified in Repository Evidence:** Git commit history (`DevNaolAyana`) and deployment/retrospective records verify **Naol Melaku Ayana**'s work across the Module 6 codebase (`api/`, `demo/streamlit_app.py`, monitoring/drift/MLflow scripts), `Dockerfile`, documentation, and verification evidence.
- **Pending Team Confirmation:** Specific completed Module 6 contributions for **Naod Mekonnen**, **Jerusalem Mulat Mekonnen**, **Mahteme Girma Mengistu (Mati)**, and **Habtamu Miessalie Melaku** are **not yet independently verified** in repository logs and remain **proposed / pending confirmation** below.

### Proposed Module 6 Responsibilities (Pending Confirmation)
*(The table below shows the proposed responsibility allocation across all five Group 16 members for final alignment and capstone presentation; unconfirmed roles are explicitly marked as proposed/pending confirmation rather than verified achievements).*

| Member | Proposed Module 6 Role | Proposed Responsibilities | Verification Status |
| :--- | :--- | :--- | :--- |
| **Naol Melaku Ayana** | Project Lead & Deployment Engineer | FastAPI backend, Docker setup, API integration, deployment demonstration, retrospective coordination. | Verified in repo (`DevNaolAyana` commits & evidence) |
| **Naod Mekonnen** | Model & Evaluation Engineer | XGBoost model, training process, experiment tracking, model metrics and evaluation. | Proposed — pending confirmation |
| **Jerusalem Mulat Mekonnen** | Data & Documentation Lead | Dataset preparation, data statement, data limitations, project documentation and responsible-use considerations. | Proposed — pending confirmation |
| **Mahteme Girma Mengistu (Mati)** | API Testing & Validation Lead | API test cases, input validation, error handling, test results and testing evidence. | Proposed — pending confirmation |
| **Habtamu Miessalie Melaku** | Monitoring & Maintenance Lead | Prediction logging, monitoring dashboard, drift detection, retraining policy and maintenance planning. | Proposed — pending confirmation |

---

## 17. References & Dataset Source

1. **Dataset:** Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification*. In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
2. **Kaggle Distribution:** Machine Learning Group (ULB) & Worldline. [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
3. **Course Reference:** FUSE AI-201 Applied Machine Learning — *Module 5 Implementation Guideline* & *Module 6 Deployment, Monitoring, Support & Maintenance Guideline*.
