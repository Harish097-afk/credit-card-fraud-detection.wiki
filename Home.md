# Credit Card Fraud Detection

A machine-learning project for identifying potentially fraudulent credit-card transactions. The repository combines class-imbalance handling, model comparison, decision-threshold tuning, evaluation metrics, and a review-capacity workflow for prioritizing risky transactions for manual investigation.

> Project status: This project includes the training pipeline, automated tests, and an interactive model comparison page. The reported performance values are based on project notebook experiments and should be treated as reference results unless reproduced in your local environment.

## Overview

Fraud detection is a classic binary classification problem with extreme class imbalance:

- Legitimate transaction: `Class = 0`
- Fraudulent transaction: `Class = 1`

Because fraud is so rare, a model that predicts “not fraud” for almost everything can produce high overall accuracy while still missing the critical fraud cases. This project focuses on ranking transactions by fraud risk and selecting a threshold or review capacity that supports real-world investigation workflows.

## Dataset

The project uses the publicly available MLG-ULB Credit Card Fraud Detection dataset from Kaggle.

Key dataset facts:

- 284,807 transactions
- 31 columns
- 492 labeled frauds (about 0.173%)
- Target column: `Class`
- `V1` to `V28` are anonymized PCA-transformed features
- `Time` is elapsed time from the first transaction
- `Amount` is the transaction amount

Important: keep the raw dataset and generated model artifacts local. Do not commit them to GitHub.

## Methodology

The project follows this workflow:

1. Validate inputs and schema
2. Create training, validation, and held-out test partitions
3. Scale `Amount` using statistics learned only from training data
4. Address class imbalance with `SMOTE` applied only to training data
5. Train a soft-voting ensemble:
   - Random Forest
   - LightGBM
   - XGBoost
6. Select a decision threshold using validation predictions
7. Evaluate on the held-out test set
8. Support manual review selection through a capacity-based ranking policy

A probability threshold and a review capacity are different operational policies:

- Threshold mode: flag all transactions above a risk cutoff
- Capacity mode: rank transactions by risk and inspect the top percentage

## Model performance

Reported test-set comparison from the project notebook:

| Model | Average Precision (AP) | ROC-AUC | Reported prediction time |
| --- | ---: | ---: | ---: |
| Soft-voting ensemble | 0.8514 | 0.9825 | 1.4253 s |
| Random Forest | 0.8378 | 0.9826 | 0.7830 s |
| XGBoost | 0.8027 | 0.9782 | 0.2038 s |
| LightGBM | 0.7792 | 0.9757 | 0.2954 s |

Interpretation:

- The soft-voting ensemble achieves the highest reported Average Precision.
- Random Forest has a marginally higher ROC-AUC.
- XGBoost is the fastest model in the reported timings.
- The ensemble is a stronger choice when the task is ranking fraud risk under severe imbalance.

## Review-capacity experiment

The project also explores operational review capacity: how many transactions must be reviewed to catch the most frauds.

Example results from the reported test set:

| Review capacity | Rows reviewed | Frauds caught | False alarms | Missed frauds | Recall | Precision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% | 285 | 88 | 197 | 11 | 88.89% | 30.88% |
| 1% | 570 | 90 | 480 | 9 | 90.91% | 15.79% |
| 2% | 1,140 | 91 | 1,049 | 8 | 91.92% | 7.98% |
| 5% | 2,849 | 93 | 2,756 | 6 | 93.94% | 3.26% |
| 10% | 5,697 | 95 | 5,602 | 4 | 95.96% | 1.67% |

This highlights the practical trade-off:
- larger review capacity catches more frauds
- but also sends many more legitimate transactions for investigation

## Repository structure

```text
credit-card-fraud-detection/
├── app.py                          # Streamlit prediction UI
├── api.py                          # FastAPI backend
├── fraud_detection.py              # preprocessing, training, and evaluation
├── review_policy.py                # review-capacity selection logic
├── train_model.py                  # training pipeline and outputs
├── compare_models.py               # model comparison script
├── requirements.txt
├── tests/                          # regression and validation tests
├── docs/
│   └── model-comparison.html       # interactive Plotly charts
├── frontend/                       # optional React frontend
├── README.md
├── DATASET_EVALUATION.md
├── RELIABILITY_IMPROVEMENTS.md
├── LICENSE
└── .github/
Download creditcard.csv from Kaggle and place it in the project folder.

