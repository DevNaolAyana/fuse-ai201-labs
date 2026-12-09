# Credit Card Fraud Detection API Documentation

## 1. Input Fields (`POST /predict`)

All inputs are validated via Pydantic (`TransactionInput` in `api/main.py`). Requests with missing fields, invalid types, or negative `Time`/`Amount` values are rejected with HTTP `422 Unprocessable Entity`.

| Field    | Type   | Valid Range | Meaning                                                                |
| :------- | :----- | :---------- | :--------------------------------------------------------------------- |
| Time     | number | `>= 0`      | Seconds elapsed between this transaction and the first in the dataset. |
| V1 - V28 | number | Any float   | 28 PCA-transformed anonymized features from the original dataset.      |
| Amount   | number | `>= 0`      | Transaction amount (`>= 0`).                                           |

## 2. Response Fields

| Field             | Type         | Meaning                                                                                               |
| :---------------- | :----------- | :---------------------------------------------------------------------------------------------------- |
| fraud_probability | number (0-1) | Uncalibrated model fraud risk score (ranking score rounded to 4 decimal places) from the XGBoost classifier. |
| decision          | text         | `"Fraud"` if `prob >= settings.threshold`, otherwise `"Legitimate"`.                                  |

## 3. Configuration (`THRESHOLD` & Paths)

- **Threshold Configuration:** `api/config.py` loads `settings.threshold` (default `0.5`) from the `THRESHOLD` environment variable (or `.env`), and `api/main.py` applies `prob >= settings.threshold` on every `POST /predict` request.
- **Artifact Paths:** `MODEL_PATH` and `SCALER_PATH` default to `models/fraud_detector_model.pkl` and `models/feature_scaler.pkl` (overridable via environment variables) and resolve cleanly from the assignment directory, repository root, or Docker `/app`.

## 4. Limits

- This API is a decision-support tool producing uncalibrated risk scores. It does not automatically freeze cards.
- It should be used alongside human fraud analysts who review the `"Fraud"` flags.
- The model was trained on 2013 European data, so it may need retraining for modern or regional transaction patterns.
