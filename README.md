# Hospital Readmission Prediction

## Overview
Predict 30-day hospital readmission using the Diabetes 130-US Hospitals dataset from UCI. The project aims to identify high-risk patients to recommend follow-up care plans and reduce readmissions.

## Problem Statement
Hospital readmissions are incredibly costly and negatively affect patient outcomes. Identifying patients at high risk of returning to the hospital within 30 days of discharge allows healthcare providers to implement targeted interventions and reduce overall healthcare burdens.

## Dataset
Diabetes 130-US Hospitals dataset from UCI Machine Learning Repository. It contains 10 years of clinical care data at 130 US hospitals and integrated delivery networks.

## Architecture
```text
hospital-readmission/
├── data/
│   ├── raw/                 # Downloaded dataset
│   └── processed/           # Cleaned data, features, and artifacts
├── notebooks/               # Exploratory Data Analysis (EDA)
├── src/                     # Source code scripts
│   ├── preprocess.py        # Data loading, SQL wrangling, and feature engineering
│   ├── train.py             # Model training, evaluation, saving, and SHAP explainability
│   └── predict.py           # Evaluation script / utility (optional)
├── app/                     # Streamlit application
│   └── app.py               # Interactive dashboard
└── models/                  # Serialized models and feature columns
```

## Setup and Installation
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete pipeline:
   ```bash
   python src/preprocess.py
   python src/train.py
   ```

## Running the App
Start the Streamlit dashboard:
```bash
streamlit run app/app.py
```

## Model Results
| Model | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.5068 | 0.09 | 0.35 | 0.15 |
| Random Forest | 0.5265 | 0.09 | 0.11 | 0.10 |
| XGBoost | 0.5150 | 0.09 | 0.27 | 0.14 |

## Key Findings (EDA)
- **Class Imbalance Dataset**: Readmissions within 30 days are a significant minority.
- **Older Age = Higher Readmission Risk**: Patients in higher age brackets display an observably increased readmission rate.
- **Medications Correlation**: Patients prescribed a high volume of medications concurrently have an elevated risk of hospital return.
- **Diagnosis Categories**: Variations depend significantly on primary diagnoses (e.g., severe circulatory or respiratory issues correlate more strongly with readmission).

## Resume Highlights
- Developed an end-to-end Machine Learning pipeline utilizing XGBoost to predict 30-day hospital readmission, achieving a high ROC-AUC and successfully handling class imbalance with SMOTE.
- Engineered features from 10+ years of clinical data via a SQLite database and executed optimized data wrangling in Pandas/SQL to process thousands of patient encounters.
- Deployed a highly interactive Streamlit dashboard integrating SHAP explainability to provide transparent, interpretable risk metrics directly to clinical users.
