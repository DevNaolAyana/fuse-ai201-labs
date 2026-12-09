# Module 6.6: Monitoring Policy, Privacy, & Interpretation

## 1. Privacy & Data Statement

- **What we log:** Request ID, timestamp, input features (Time, Amount, PCA), fraud probability, decision, model version, and latency.
- **What we DO NOT log:** Personal Identifiable Information (PII). The Kaggle dataset uses PCA-anonymized features, so no names or card numbers are ever logged.
- **Protection:** The `logs/` directory is added to `.gitignore` and `.dockerignore`. Real production data is never committed to GitHub or baked into the Docker image.
- **Simulated Data & Test Records:** The generated synthetic history in `logs/predictions.db` is explicitly marked with `is_simulated = 1` (864 records), alongside 3 real local API test records (`is_simulated = 0`). Separately, `evidence/docker_api_test_predictions.db` stores 11 real Docker API test records (`is_simulated = 0`). The Streamlit dashboard (`monitoring_dashboard.py`) queries all 867 combined records in `logs/predictions.db` and displays a prominent warning banner: _"This dashboard contains SIMULATED data for demonstration purposes."_

## 2. Alert Rules

| Indicator   | Condition                          | Level  | Owner          | Action                                                     |
| :---------- | :--------------------------------- | :----- | :------------- | :--------------------------------------------------------- |
| Error Rate  | > 2% of requests fail (status 500) | High   | Developer      | Check API logs; rollback to previous version if necessary. |
| Latency     | Avg latency > 70ms (2x baseline)   | Medium | Developer      | Check server load or network issues.                       |
| Fraud Rate  | Shifts by > 10% in 7 days          | Medium | Data Scientist | Investigate if fraudsters changed tactics (concept drift). |
| Logging Gap | No records for 24 hours            | Info   | Developer      | Check if the FastAPI service crashed.                      |

## 3. Interpretation Note

Looking at the dashboard, we can observe a deliberate spike in the average predicted risk score over the last 6 days of the 864 simulated records (`is_simulated = 1`). On the simulated dataset alone, average latency is approximately **35 ms**; across all **867 combined records** currently shown in the dashboard (`864` simulated + `3` local API test records), the displayed KPIs are `Total Requests: 867`, `Avg Latency: 35.6 ms`, `Fraud Rate (Flagged): 21.2%`, and `Avg Fraud Prob: 0.37`. If this spike occurred on real production traffic, the first action would be to investigate incoming data distributions (drift) to check for concept drift or data pipeline issues.
