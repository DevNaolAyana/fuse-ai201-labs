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

## 5. Simulated Monitoring and Drift Logs

- **Monitoring Database:** The production monitoring SQLite database (`logs/predictions.db`) contains **864 simulated prediction records** generated via `simulate_logs.py`.
- **Not Real Customer Data:** These monitoring records are **entirely synthetic simulations**, not real customer transactions or live banking traffic. They are explicitly tagged in the database schema with `is_simulated = 1`.
- **Purpose of Simulation:** The simulated logs represent a 15-day timeline of incoming API transactions (spanning October 19, 2026 to November 2, 2026) to test and validate:
  1. The SQLite logging database integration in `api/logging_db.py`.
  2. The interactive Streamlit monitoring dashboard in `monitoring_dashboard.py`.
  3. Automated statistical drift detection in `drift_detection.py`.
- **Deliberate Drift Injection:** Prediction drift was **deliberately introduced** in the simulated data: transactions generated during the final 6 days of the 15-day window had an artificial probability elevation (+0.15 on average) injected into their risk distribution. This was done intentionally to test whether the two-sample Kolmogorov-Smirnov (KS) test in `drift_detection.py` would successfully detect distributional shifts and trigger the automated drift alert (KS statistic: 0.2395, p-value: 0.0000).

---

## 6. Summary Comparison Table

| Data Component | Source / Origin | Volume | Synthetic vs. Real | Role in Project |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle European Dataset** | ULB / Worldline (Sept 2013) | 284,807 raw (283,726 clean) | Real historical cardholder transactions (anonymized via PCA) | Offline training, baseline validation, and held-out test evaluation |
| **SMOTE Samples** | Algorithmically synthesized (`imblearn`) | Balanced training partition | Synthetic mathematical feature vectors | Training-time minority class balancing (training set only) |
| **Monitoring Logs** | `simulate_logs.py` (`logs/predictions.db`) | 864 records | 100% simulated (tagged `is_simulated = 1`) | Operational testing of monitoring dashboard, drift detection, and alerting |
