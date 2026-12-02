import os
import shutil
import tempfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Isolate test prediction logs from existing monitoring/evidence databases
_TEST_LOG_DIR = tempfile.mkdtemp(prefix="fraud_api_test_")
os.environ["LOG_DB_PATH"] = os.path.join(_TEST_LOG_DIR, "test_predictions.db")

import api.main as api_main
from api.main import app, _resolve_artifact_path

client = TestClient(app)


@pytest.fixture(scope="session", autouse=True)
def cleanup_test_logs():
    yield
    shutil.rmtree(_TEST_LOG_DIR, ignore_errors=True)


GOOD_PAYLOAD = {
    "Time": 406.0,
    "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 3.99, "V5": -0.52,
    "V6": -1.43, "V7": -2.54, "V8": 1.39, "V9": -2.77, "V10": -2.77,
    "V11": 3.20, "V12": -2.90, "V13": -0.60, "V14": -4.29, "V15": 0.39,
    "V16": -1.14, "V17": -2.83, "V18": -0.02, "V19": 0.42, "V20": 0.13,
    "V21": 0.52, "V22": -0.04, "V23": -0.47, "V24": 0.32, "V25": 0.04,
    "V26": 0.18, "V27": 0.26, "V28": -0.14,
    "Amount": 239.93
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction():
    response = client.post("/predict", json=GOOD_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert "fraud_probability" in data
    assert "decision" in data
    assert 0 <= data["fraud_probability"] <= 1


def test_missing_field():
    # Missing 'Amount'
    bad_payload = GOOD_PAYLOAD.copy()
    del bad_payload["Amount"]
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_invalid_type():
    # Amount is a string instead of number
    bad_payload = GOOD_PAYLOAD.copy()
    bad_payload["Amount"] = "two hundred"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_negative_time():
    bad_payload = GOOD_PAYLOAD.copy()
    bad_payload["Time"] = -1.0
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_negative_amount():
    bad_payload = GOOD_PAYLOAD.copy()
    bad_payload["Amount"] = -10.5
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_configured_threshold(monkeypatch):
    # High threshold above GOOD_PAYLOAD probability (~0.9981) -> Legitimate
    monkeypatch.setattr(api_main.settings, "threshold", 0.9999)
    high_resp = client.post("/predict", json=GOOD_PAYLOAD)
    assert high_resp.status_code == 200
    assert high_resp.json()["decision"] == "Legitimate"

    # Low threshold below zero-PCA payload probability (~0.1721) -> Fraud
    low_payload = {"Time": 406.0, "Amount": 239.93, **{f"V{i}": 0.0 for i in range(1, 29)}}
    monkeypatch.setattr(api_main.settings, "threshold", 0.1)
    low_resp = client.post("/predict", json=low_payload)
    assert low_resp.status_code == 200
    assert low_resp.json()["decision"] == "Fraud"


def test_artifact_path_resolution(monkeypatch, tmp_path):
    # Simulate running from a working directory without a local models/ folder (e.g., repo root)
    monkeypatch.chdir(tmp_path)
    resolved_model = _resolve_artifact_path("models/fraud_detector_model.pkl", "models/fraud_detector_model.pkl")
    resolved_scaler = _resolve_artifact_path("models/feature_scaler.pkl", "models/feature_scaler.pkl")
    assert resolved_model.is_absolute()
    assert resolved_scaler.is_absolute()
    assert resolved_model.exists()
    assert resolved_scaler.exists()
