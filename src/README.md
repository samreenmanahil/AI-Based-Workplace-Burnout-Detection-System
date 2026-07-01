# AI-Based Workplace Burnout Detection System

This project develops a machine learning pipeline for early workplace burnout detection using structured employee data.

## Project Aim

The aim is to predict employee burnout risk using machine learning models and explain model predictions using SHAP.

## Dataset

The dataset used is:

`tech_mental_health_burnout.csv`

Original size:

- 150,000 rows
- 25 columns

The target variable was converted into binary classification:

- `0` = No Burnout
- `1` = Burnout

## Project Structure

```text
My MSc Project/
│
├── data/
│   └── tech_mental_health_burnout.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── balance_data.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── encoding.py
│   ├── smote_balance.py
│   ├── random_forest.py
│   ├── xgboost_model.py
│   ├── compare_models.py
│   ├── shap_analysis.py
│   └── evaluation_figures.py
│
├── models/
├── outputs/
├── main.py
├── requirements.txt
└── README.md