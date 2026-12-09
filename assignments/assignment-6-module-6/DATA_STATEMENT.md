# Data Statement: Credit Card Fraud Detection Project
**Project:** Credit Card Fraud Detection Prototype (Group 16)  
**Course:** FUSE AI-201 | Module 6: AI Deployment, Monitoring, Support & Maintenance  

---

## 1. Overview and Purpose

This document provides a formal, transparent Data Statement detailing the origins, transformations, and synthesis of all data utilized across the development, evaluation, and monitoring stages of the Credit Card Fraud Detection system. 

It explicitly distinguishes between:
1. **Original Historical Benchmark Data** (used for model training and offline test evaluation).
2. **SMOTE-Generated Synthetic Training Data** (used strictly for training-time class balancing).
3. **Simulated Production Monitoring Logs** (used strictly for demonstrating monitoring, drift detection, and alerting workflows).
4. **Real API Verification Test Records** (generated solely during local and Docker API testing—not live production customer traffic).

---

## 2. Original Benchmark Dataset

- **Dataset Source:** The original dataset is the publicly available *Credit Card Fraud Detection* dataset distributed via [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), collected and curated through a research collaboration between Worldline and the Machine Learning Group (MLG) at Université Libre de Bruxelles (ULB).
- **Timeframe & Scope:** The records capture card transactions made by European cardholders over a two-day period in **September 2013**.
- **Nature of the Data:** This is **historical, anonymized data**, not live transaction data.
- **Volume & Class Distribution:** The raw dataset comprises **284,807 transactions**, of which **492 are fraudulent** (a minority class prevalence of 0.172%).
- **Feature Structure:**
  - `Time`: Elapsed seconds between each transaction and the first transaction in the dataset.
  - `V1`–`V28`: 28 continuous numerical features resulting from a Principal Component Analysis (PCA) transformation applied by the original data providers to protect cardholder identity and sensitive financial information.
  - `Amount`: Monetary transaction amount.
  - `Class`: Binary ground-truth target label (`0` = Legitimate, `1` = Fraudulent).

---

## 3. Data Cleaning and Preprocessing

- **Duplicate Removal:** Prior to model splitting and evaluation, an audit identified **1,081 exact duplicate rows**. These duplicates were purged, resulting in a cleaned dataset of **283,726 unique transactions** (containing **473 fraud cases**, 0.1667% prevalence).
- **Data Partitioning:** A stratified 80/20 train/test split was applied, allocating 226,980 transactions (378 fraud cases) to the training partition and 56,746 transactions (95 fraud cases) to the held-out evaluation partition.
- **Feature Standardization:** `StandardScaler` was fitted strictly on the training partition's `Time` and `Amount` features to prevent data leakage, and subsequently applied to transform both train and test partitions. PCA components (`V1`–`V28`) remained in their native scale.

---

## 4. Synthetic Training Samples (SMOTE)

- **Class Balancing Method:** Due to the extreme imbalance (less than 2 fraud cases per 1,000 transactions), the Synthetic Minority Over-sampling Technique (**SMOTE**, `k_neighbors=5`, `random_state=42`) was applied.
- **Application Boundary:** SMOTE was applied **strictly to the training fold**, generating synthetic fraud instances to establish a 1:1 class ratio for model optimization.
- **Evaluation Integrity:** No SMOTE-generated samples were ever placed into the held-out test set or the evaluation partition. All reported benchmark metrics reflect performance exclusively on genuine historical transaction records.

---

## 5. Simulated Monitoring Logs & Real API Test Records

- **Monitoring Database (`logs/predictions.db`):** Currently contains **867 total records**:
  - **864 simulated monitoring records** (`is_simulated = 1`), generated synthetically via `simulate_logs.py`.
  - **3 real local API test records** (`is_simulated = 0`, HTTP 200), logged during local API verification testing.
- **Docker Verification Database (`evidence/docker_api_test_predictions.db`):** Separately stores **11 real Docker API test records** (`is_simulated = 0`, HTTP 200) captured during containerized API verification.
- **Not Production Customer Data:** Neither the 864 simulated records nor the local/Docker API test records (3 and 11 records) represent live banking or production customer traffic. The simulated logs are synthetic simulations explicitly tagged `is_simulated = 1`, while the `is_simulated = 0` records were created strictly during controlled verification tests.
- **Purpose of Simulation:** The 864 simulated logs represent a 15-day timeline of synthetic API traffic (spanning October 19, 2026 to November 2, 2026) to test and validate:
  1. The SQLite logging database integration in `api/logging_db.py`.
  2. The interactive Streamlit monitoring dashboard in `monitoring_dashboard.py`.
  3. Automated statistical drift detection in `drift_detection.py` (which filters `WHERE is_simulated = 1`).
- **Deliberate Drift Injection:** Prediction drift was **deliberately introduced** in the simulated data: transactions generated during the final 6 days of the 15-day window had an artificial probability elevation (+0.15 on average) injected into their risk distribution. This was done intentionally to test whether the two-sample Kolmogorov-Smirnov (KS) test in `drift_detection.py` would successfully detect distributional shifts and trigger the automated drift alert (Reference: 604 rows, Current: 260 rows, KS statistic: 0.2395, p-value: 0.0000).

---

## 6. Summary Comparison Table

| Data Component | Source / Origin | Volume | Synthetic vs. Real | Role in Project |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle European Dataset** | ULB / Worldline (Sept 2013) | 284,807 raw (283,726 clean) | Real historical cardholder transactions (anonymized via PCA) | Offline training, baseline validation, and held-out test evaluation |
| **SMOTE Samples** | Algorithmically synthesized (`imblearn`) | Balanced training partition | Synthetic mathematical feature vectors | Training-time minority class balancing (training set only) |
| **Simulated Monitoring Logs** | `simulate_logs.py` (`logs/predictions.db`) | 864 records | 100% simulated (tagged `is_simulated = 1`) | Operational testing of monitoring dashboard, drift detection, and alerting |
| **Local API Test Records** | Local API test calls (`logs/predictions.db`) | 3 records | Real API test payloads (tagged `is_simulated = 0`, not production traffic) | Local FastAPI inference & logging verification |
| **Docker API Test Records** | Docker API test calls (`evidence/docker_api_test_predictions.db`) | 11 records | Real API test payloads (tagged `is_simulated = 0`, not production traffic) | Containerized FastAPI verification evidence |
