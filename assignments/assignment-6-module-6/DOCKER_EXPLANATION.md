# Sub-Module 6.3: Containerization with Docker

## What is Docker?

Docker packages the application and its entire environment (code, runtime, libraries, and configuration) into a single self-contained unit called a container. This ensures the API runs identically across developer machines, testing environments, and cloud platforms.

## The Dockerfile

The `Dockerfile` in this directory defines a **single-stage** container build for our Credit Card Fraud Detection API:

1. **Base Image:** Uses `python:3.11-slim` to keep the container lightweight.
2. **System Dependencies:** Installs `build-essential` and `libgomp1` (required by XGBoost).
3. **Python Dependencies:** Copies `requirements.txt` and installs required Python packages.
4. **Application Code & Artifacts:** Copies `api/` and `models/` into `/app` (while `.dockerignore` excludes `data/`, `logs/`, `.env`, notebooks, and MLflow files).
5. **Execution:** Exposes port `8000` and runs the FastAPI app using `uvicorn api.main:app --host 0.0.0.0 --port 8000`.

## How to Build and Run

From the `assignments/assignment-6-module-6` directory:

```bash
docker build -t fraud-detection-api .
docker run -d --name fraud-api -p 8000:8000 fraud-detection-api
```

## Persistence Limitation

The FastAPI service writes inference records to SQLite (`logs/predictions.db`) inside the container. Because the default `docker run` command does not attach a persistent host volume mount, container logs are **ephemeral** and are lost when the container is removed. For persistent storage, mount a host directory when running the container:

```bash
docker run -d --name fraud-api -p 8000:8000 -v ${PWD}/logs:/app/logs fraud-detection-api
```
