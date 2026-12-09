# Sub-Module 6.3: Containerization with Docker

## What is Docker?

Docker packages the application and its entire environment (code, runtime, libraries, and configuration) into a single self-contained unit called a container. This ensures the API runs identically across developer machines, testing environments, and cloud platforms.

## The Optimized CPU-Only Dockerfile

The updated `Dockerfile` in this directory defines a **single-stage, CPU-only** container build for our Credit Card Fraud Detection API:

1. **Base Image:** Uses `python:3.13-slim` (matching the local Python 3.13 environment and satisfying `xgboost-cpu==3.4.1`, which requires Python `>=3.12`).
2. **System Dependencies:** Installs only `libgomp1` (OpenMP runtime required by XGBoost), omitting `build-essential` since runtime wheels are prebuilt.
3. **Minimal CPU-Only Runtime Dependencies:** Installs only the packages needed by `api/`: `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings==2.16.2`, `joblib`, `numpy`, `pandas`, `scikit-learn==1.9.0`, and `xgboost-cpu==3.4.1` (avoiding the 336.6 MB `nvidia_nccl_cu12` CUDA wheel and heavy notebook/UI/tracking tools; `requirements.txt` remains unchanged for local development, training, notebooks, monitoring, and Streamlit).
4. **Application Code & Artifacts:** Copies `api/` and `models/` into `/app` (while `.dockerignore` excludes `data/`, `logs/`, `.env`, notebooks, and MLflow files).
5. **Execution:** Exposes port `8000` and runs `uvicorn api.main:app --host 0.0.0.0 --port 8000`.

## Build & Verification Commands

From the `assignments/assignment-6-module-6` directory:

```bash
# Initial baseline image (preserved as fraud-detection-api:latest, 3.36 GB)
docker build -t fraud-detection-api .
docker run -d --name fraud-api -p 8000:8000 fraud-detection-api

# Final optimized CPU-only verification image (699 MB)
docker build -t fraud-detection-api:module6-final .
docker run -d --name fraud-api-final-check -p 8001:8000 fraud-detection-api:module6-final
```

### Final Verification Summary (`fraud-detection-api:module6-final`)
- Verified on `fraud-api-final-check` (`localhost:8001->8000`): `GET /health` (`200`), `GET /docs` (`200`), valid `POST /predict` (`200`, `fraud_probability: 0.9981`, `decision: "Fraud"`), negative `Time` (`422`), negative `Amount` (`422`).
- Verified configurable threshold via temporary container (`-e THRESHOLD=0.9999` on port `8002`): valid `POST /predict` returned HTTP `200` with `decision: "Legitimate"`.
- Evidence captured in `evidence/09-docker-final-verification.png`.

## Persistence Limitation

The FastAPI service writes inference records to SQLite (`logs/predictions.db`) inside the container. Because the default `docker run` command does not attach a persistent host volume mount, container logs are **ephemeral** and are lost when the container is removed. For persistent storage, mount a host directory when running the container:

```bash
docker run -d --name fraud-api -p 8000:8000 -v ${PWD}/logs:/app/logs fraud-detection-api:module6-final
```
