# Cloud Deployment Plan (Render)

## Platform Comparison

- **Render:** Free tier, simple GitHub integration, supports Docker. Good for demos (but cold starts take ~50 seconds).
- **Hugging Face Spaces:** Free, great for ML demos, but requires modifying the Dockerfile to run on their specific ports.
- **Decision:** Render is the best choice because it natively builds our `Dockerfile` and allows environment variable injection via the dashboard.

## Deployment Steps (If executed on Render)

1. Push the project to a GitHub repository.
2. Log into Render.com and create a new "Web Service".
3. Connect the GitHub repository. Set Runtime to "Docker".
4. Under Environment Variables, add `MODEL_PATH`, `SCALER_PATH`, and `THRESHOLD` (values from `.env.example`).
5. Set the Health Check Path to `/health`.
6. Deploy. Render will build the Docker image and provide a public URL.

## Configuration & Secrets Evidence

- Secrets are **not** hardcoded in the code.
- The `.gitignore` excludes `.env`.
- The `.dockerignore` excludes `.env` so it doesn't get baked into the Docker image.
- `api/config.py` uses `pydantic-settings` to load variables from the environment.

## Cold-Start Management

On Render's free tier, the service sleeps after 15 minutes of inactivity. The first request wakes it up, taking ~50 seconds.
**Plan:** 5 minutes before a live demo or video presentation, the team would send a request to the `/health` endpoint to wake up the server before live predictions.

## Rollback Plan

1. **Last known good version:** Use the most recent verified commit on the `main` branch (or create a release tag such as `v1.0` when deploying to cloud).
2. **How to redeploy:** In the Render dashboard, select the previous verified commit from the deploy history and click "Redeploy".
3. **Who:** Project Lead / Deployment Owner.
4. **User communication:** If a rollback is required during a demonstration or pilot, notify the instructor and group via the team communication channel.

## Statement of Deployment Status

_Note: Public cloud deployment to Render was **not executed**. Locally, the initial Docker image (`fraud-detection-api:latest` / container `fraud-api`) was verified on port `8000` (11 logged test calls in `evidence/docker_api_test_predictions.db`), and the final optimized CPU-only image (`fraud-detection-api:module6-final`, `python:3.13-slim`, `xgboost-cpu==3.4.1`, 699 MB) was verified on port `8001` (`fraud-api-final-check`) and port `8002` (`THRESHOLD=0.9999`)—passing `/health`, `/docs`, valid `/predict`, negative `Time`/`Amount` `422` validation, and threshold configuration checks (`evidence/09-docker-final-verification.png`), alongside `8/8` passing local `pytest` tests. This document serves as the cloud deployment plan._
