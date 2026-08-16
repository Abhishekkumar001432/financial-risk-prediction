# 🏦 Financial Risk Analysis & Bankruptcy Prediction

An end-to-end Machine Learning project designed to evaluate company financial health and predict insolvency risk using quantitative risk indicators. The project features exploratory data analysis, comparative model evaluation, and an interactive Streamlit web dashboard for real-time risk assessment.

---

## 📌 Project Overview

* **Goal:** Classify company risk profiles as **Bankruptcy** or **Non-Bankruptcy**.
* **Dataset Size:** 250 enterprise records across 6 core risk factors.
* **Best Performing Model:** **Logistic Regression** (100% Accuracy & F1-Score on test evaluation data).
* **Interface:** Interactive web app built with **Streamlit**.

---

## 📊 Risk Indicators (Features)

All feature values are normalized into three risk categories: `0.0` (Low), `0.5` (Medium), and `1.0` (High).

* **Industrial Risk:** Sector-wide volatility and industry instability.
* **Management Risk:** Leadership competence, corporate governance, and decision quality.
* **Financial Flexibility:** Access to credit, liquidity reserves, and capital raising capacity.
* **Credibility:** Credit rating score and reliability in debt servicing.
* **Competitiveness:** Market positioning, market share, and competitive advantage.
* **Operating Risk:** Operational efficiency, cost stability, and supply chain exposure.

---

## 📂 Repository Structure

```text
project 4/
│
├── data/
│   └── Bankruptcy_prevention_Dataset.csv   # Raw dataset
│
├── models/                                 # Exported production models
│   ├── best_model.pkl
│   └── label_encoder.pkl
│
├── notebooks/
│   ├── saved_models/                       # Notebook output artifacts
│   └── P696_Bankruptcy_Prevention.ipynb    # Main EDA & ML Pipeline Notebook
│
├── app.py                                  # Streamlit Web Application
├── README.md                               # Project documentation
└── requirements.txt                        # Python dependencies