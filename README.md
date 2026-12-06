# Geldium Delinquency Prediction & Responsible AI Collections Strategy

[![Certification](https://img.shields.io/badge/Tata%20Forage-GenAI%20Data%20Analytics-1B365D)](assets/Tata_GenAI_Data_Analytics_Certificate.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](src/model.py)

An end-to-end credit delinquency risk analysis, fairness-aware predictive modeling framework, executive collections report, and agentic AI roadmap developed for **Geldium** as part of the **Tata GenAI Powered Data Analytics Job Simulation**.

---

## Project Overview

Financial institutions face dual challenges in collections: identifying at-risk borrowers early enough to prevent default while ensuring automated interventions remain fair, explainable, and compliant with fair-lending standards. This repository translates raw customer credit data (`500` records, `19` features, `16.0%` baseline delinquency rate) into:

1. **Exploratory Data Analysis & Risk Profiling (`Task 1`):** Uncovered missingness patterns (`Income` ~7.8%, `Loan_Balance` ~5.8%), inconsistent `Employment_Status` labels, over-limit `Credit_Utilization` anomalies (`>100%`), clipping floors (`0.05` utilization, `0.10` DTI), and early behavioral risk drivers.
2. **Fairness-Aware Predictive Modeling (`Task 2`):** Built a leak-free, class-balanced **Regularized Logistic Regression** pipeline with recency-weighted 6-month payment stress features and subgroup **Disparate Impact (Four-Fifths Rule)** auditing.
3. **Executive Collections Strategy Report (`Task 3`):** Translated technical model outputs into a two-page stakeholder report for the Head of Collections featuring a **SMART Early-Warning Outreach Program** targeting high-utilization accounts (`>70%`) to reduce 90-day delinquency roll rates by `15%`.
4. **Autonomous & Responsible AI Roadmap (`Task 4`):** Designed an executive blueprint for an Agentic AI Collections System separating autonomous low-friction nudges from human-in-the-loop hardship restructuring, backed by ECOA/GDPR compliance guardrails.

---

## Repository Structure

```text
geldium-delinquency-risk-ai/
├── assets/
│   └── Tata_GenAI_Data_Analytics_Certificate.pdf   # Verified Forage completion certificate
├── data/
│   └── raw/
│       └── Delinquency_prediction_dataset.xlsx     # Customer credit & 6-month payment dataset
├── reports/
│   ├── Task1_EDA_Summary_Report.pdf                # Exploratory Data Analysis & anomaly profiling
│   ├── Task2_Predictive_Model_Plan.docx            # Conceptual ML pipeline, justification & evaluation plan
│   ├── Task3_Business_Summary_Report.docx          # 2-page Head of Collections strategy & SMART plan
│   └── Task4_AI_Collections_Strategy.pptx          # Executive presentation on Agentic AI collections
├── src/
│   ├── __init__.py
│   ├── features.py                                 # Custom Scikit-Learn transformer for EDA cleaning & feature engineering
│   ├── model.py                                    # Regularized Logistic Regression pipeline with proxy-bias controls
│   └── evaluate.py                                 # Stratified 5-Fold CV, threshold sweep & Four-Fifths fairness audit
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Key Analytical & Fairness Findings

* **Top Risk Drivers:** Repeated missed payments (`Missed_Payments`), recent 6-month payment deterioration (`Month_4`–`Month_6`), elevated revolving credit utilization (`Credit_Utilization > 70%`, including over-limit balances), low `Credit_Score`, and high `Debt_to_Income_Ratio`.
* **Proxy Bias Discovery & Mitigation:**
  * Including `Location` introduced small-sample geographic skew (`63.6%` flagged in Los Angeles vs. `16.3%` in New York).
  * Including `Credit_Card_Type` (`Student` cards) indirectly penalized young borrowers (`18–30`) with higher false-positive rates (`51.1%`) despite lower actual delinquency (`14.6%`).
  * **Mitigation:** Excluded `Age`, `Location`, and `Credit_Card_Type` from model training features while retaining them in post-hoc fairness audit tables.

---

## Quickstart

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/<your-username>/geldium-delinquency-risk-ai.git
   cd geldium-delinquency-risk-ai
   pip install -r requirements.txt
   ```

2. **Run Stratified 5-Fold Cross-Validation & Fairness Audit:**
   ```bash
   python -m src.evaluate --data data/raw/Delinquency_prediction_dataset.xlsx --threshold 0.50
   ```

---

## Certificate & Verification

* **Program:** Tata – GenAI Powered Data Analytics Job Simulation (Forage)
* **Completed:** December 6, 2026
* **Enrolment Verification Code:** `6b1410dcd20019c55768ea85`
* **User Verification Code:** `69f099e86aa2c4fec0d1a018`
