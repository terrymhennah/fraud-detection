# 🔍 Fraud Detection & Network Security — End-to-End Data Science Project

**By Terry Manu Hennah** | [terrymanu.com](https://terrymanu.com) | [WebIQ Analytics](https://webiqanalytics.com)

---

## Overview

This project demonstrates a complete fraud detection pipeline — from raw transaction data through to a live interactive dashboard — combining classical machine learning, Bayesian inference, and network security analysis.

Built as part of an ongoing MSc in Data Science at UWE Bristol, and as a portfolio piece for [WebIQ Analytics](https://webiqanalytics.com), a UK marketing measurement and analytics consultancy.

The dataset is the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 real-world transactions with a 0.172% fraud rate. Exactly the kind of severe class imbalance you encounter in production fraud and marketing attribution work.

---

## Project Structure

```
fraud-detection/
├── data/
│   ├── raw/                    # Original creditcard.csv (not committed — download via kagglehub)
│   └── processed/              # Cleaned and feature-engineered dataset
├── notebooks/
│   ├── stage1_eda/             # Exploratory data analysis
│   ├── stage2_models/          # ML model comparison
│   ├── stage3_bayesian/        # PyMC Bayesian logistic regression
│   └── stage4_security/        # Network anomaly detection scripts
├── dashboard/
│   └── dashboard.py            # Plotly Dash interactive dashboard
├── reports/
│   ├── class_distribution.png
│   ├── amount_distribution.png
│   ├── fraud_by_hour.png
│   ├── correlation_heatmap.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── model_comparison.csv
│   ├── bayesian_trace.png
│   ├── bayesian_posteriors.png
│   ├── bayesian_predictions.png
│   └── network_anomalies.csv
└── README.md
```

---

## The Four Stages

### Stage 1 — Exploratory Data Analysis

Understanding the data before touching a model. The 0.172% fraud rate creates extreme class imbalance — the kind of problem that breaks naive accuracy metrics and demands careful handling.

**Key findings:**
- 284,807 transactions across two days
- 492 fraud cases — severe imbalance requiring SMOTE
- Fraud transactions skew towards smaller amounts (median £22 vs £97 legitimate)
- Fraud rate peaks during early morning hours (midnight–4am)
- PCA features V4, V11, V12 show strongest fraud signal

### Stage 2 — Machine Learning Models

Three models trained with SMOTE oversampling to handle class imbalance, evaluated on AUC-ROC and Precision-Recall curves (not accuracy — meaningless on imbalanced data).

| Model | AUC-ROC | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) |
|---|---|---|---|---|
| Logistic Regression | 0.9718 | 0.054 | 0.908 | 0.102 |
| Random Forest | 0.9733 | 0.856 | 0.847 | 0.851 |
| **XGBoost** | **0.9810** | 0.766 | 0.867 | 0.813 |

**XGBoost wins on AUC-ROC.** Logistic Regression's near-zero precision illustrates why raw accuracy is a useless metric on imbalanced problems — it flags everything as fraud to achieve high recall, generating enormous false alarm rates that would be operationally unworkable.

### Stage 3 — Bayesian Fraud Detection (PyMC)

Rather than point estimates, Bayesian logistic regression produces full posterior distributions over every coefficient. This is the same probabilistic thinking applied in marketing mix modelling — instead of "V4 has effect -3.2", you get "V4 has effect -3.2 ± 0.4, 95% credible interval [-4.0, -2.4]".

**Results on 2,492 sample transactions:**

| Metric | Score |
|---|---|
| AUC-ROC | 0.9730 |
| Precision (Fraud) | 0.96 |
| Recall (Fraud) | 0.84 |
| F1 (Fraud) | 0.90 |
| Overall Accuracy | 0.96 |

Competitive with XGBoost — but with uncertainty quantification on every prediction. In a production fraud system, knowing *how confident* the model is matters as much as the prediction itself.

### Stage 4 — Network Security & Anomaly Detection

Two-part security layer:

**Part 1 — Offensive recon (Kali Linux):**
- nmap TCP scan to map all containers on the Docker network
- sqlmap database fingerprinting and data exfiltration against MySQL
- Full schema enumeration and table dump

**Part 2 — Defensive detection (Isolation Forest):**
- Simulated network logs with injected anomalous traffic
- Isolation Forest trained on bytes sent, packets, duration, destination port
- Detected 100% of real anomalies with 77% precision
- Correctly flagged the sqlmap attack traffic from Stage 4 Part 1

| Metric | Score |
|---|---|
| Recall (Anomalies) | 100% |
| Precision (Anomalies) | 77% |
| Overall Accuracy | 99% |

---

## Dashboard

Interactive Plotly Dash dashboard consolidating all four stages:

- KPI cards (total transactions, fraud rate, best AUC-ROC)
- Class distribution and transaction amount comparisons
- Fraud rate by hour of day
- Model performance comparison across all four approaches
- Network anomaly scatter plot (Bytes Sent vs Packets)
- PCA feature importance (fraud vs legitimate)

**To run:**
```bash
python3 dashboard/dashboard.py
```
Open `http://localhost:8051` in your browser.

---

## Environment

Built inside a Docker-based multi-OS environment:

| Container | Purpose |
|---|---|
| Ubuntu (Kasm) | JupyterLab, data science stack, Dash dashboard |
| Kali Linux (Kasm) | nmap, sqlmap, Wireshark, network security |
| PostgreSQL 16 | Relational data store (dbt pipeline — coming soon) |
| MySQL 8.4 | SQL injection target for security testing |
| MongoDB 7 | Document store |
| Redis 7 | Cache layer |

**Python stack:** PyMC 5.25, ArviZ 0.23, scikit-learn, XGBoost, imbalanced-learn, Plotly Dash, pandas, numpy

---

## Reproducing the Results

**1. Clone the repo:**
```bash
git clone https://github.com/terrymanu/fraud-detection.git
cd fraud-detection
```

**2. Download the dataset:**
```python
import kagglehub
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
# Copy creditcard.csv to data/raw/
```

**3. Install dependencies:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn pymc arviz plotly dash dash-bootstrap-components kagglehub
```

**4. Run notebooks in order:**
- `notebooks/stage1_eda/stage1_eda.ipynb`
- `notebooks/stage2_models/stage2_models.ipynb`
- `notebooks/stage3_bayesian/stage3_bayesian.ipynb`

**5. Run the dashboard:**
```bash
python3 dashboard/dashboard.py
```

---

## Connection to Marketing Analytics

This project deliberately mirrors the statistical challenges in marketing measurement:

- **Class imbalance** in fraud ↔ **rare conversion events** in MMM
- **Bayesian logistic regression** here ↔ **PyMC-Marketing** for media mix modelling  
- **Uncertainty quantification** on fraud predictions ↔ **credible intervals** on channel ROI
- **Isolation Forest anomaly detection** ↔ **outlier detection** in marketing time series

The same probabilistic toolkit that identifies fraudulent transactions identifies whether a TV spend coefficient is genuinely different from zero — or just noise.

---

## About

**Terry Manu Hennah** is the founder of [WebIQ Analytics](https://webiqanalytics.com), a UK marketing measurement consultancy specialising in Marketing Mix Modelling, Analytics Engineering, and CRO. He holds an MSc in Data Science (UWE Bristol, in progress) and serves as Lead Data Analyst & Optimisation Strategist at Inviqa (Havas Group).

- 🌐 Portfolio: [terrymanu.com](https://terrymanu.com)
- 💼 Consultancy: [webiqanalytics.com](https://webiqanalytics.com)
- 📧 Contact: [terry.hennah@webiqanalytics.com](mailto:terry.hennah@webiqanalytics.com)
- 📅 Book a call: [calendly.com/webiqanalytics/30min](https://calendly.com/webiqanalytics/30min)

---

*WebIQ Analytics — Marketing measurement that drives business growth.*
