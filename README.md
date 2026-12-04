# Predictive Maintenance – End-to-End MLOps Project

## 1. Project Overview

This project focuses on building a Machine Learning-based Predictive Maintenance system to identify potential machine failures using sensor data.

The project follows an MLOps workflow covering data preprocessing, data validation, model training, evaluation, experiment tracking, model explainability, and data drift monitoring.

## 2. Business Problem / Objectives

Unexpected machine failures can lead to production downtime, increased maintenance costs, and reduced operational efficiency.

The objective of this project is to:
- Predict potential machine failures using historical sensor data.
- Identify important factors contributing to machine failures.
- Compare multiple machine learning models.
- Validate data quality before model training.
- Monitor data drift to identify changes in incoming production data.

## 3. Dataset Description

The project uses four datasets:

| Dataset | Description |
|---|---|
| train.csv | Training dataset used for model development |
| raw.csv | Original dataset |
| current.csv | Current production-like dataset for drift analysis |
| stress.csv | Stress-test dataset for drift analysis |

## 4. Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Imbalanced-learn (SMOTE)
- Pandera
- MLflow
- Evidently AI
- SHAP
- Matplotlib & Seaborn
- Jupyter Notebook

## 5. Data Cleaning and Preprocessing

- Dataset inspection and exploratory analysis.
- Handling missing values and data inconsistencies.
- Feature preparation and preprocessing.
- Class imbalance analysis.
- Application of SMOTE to address class imbalance.

## 6. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand:
- Feature distributions.
- Machine failure patterns.
- Class imbalance.
- Relationships between sensor variables.
- Important features associated with machine failures.

## 7. Model Training and Evaluation

Multiple machine learning algorithms were trained and evaluated.

Models included:
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

**Model Comparison – Macro F1 Score**

| Model | Macro F1 |
|---|---:|
| Random Forest | 0.7355 |
| XGBoost | 0.7274 |
| LightGBM | 0.7296 |
| Logistic Regression | 0.5312 |

Random Forest achieved the highest Macro F1 score among the compared models.

## 8. MLOps Implementation

### Data Validation – Pandera
Used Pandera to validate dataset structure, column types, and feature constraints.

### Experiment Tracking – MLflow
Used MLflow to track machine learning experiments and model performance.

### Data Drift Monitoring – Evidently
Generated drift reports to compare current and stress datasets against the reference data.

### Model Explainability – SHAP
Used SHAP to understand feature contributions and model predictions.

## 9. Key Findings and Insights

- Random Forest achieved the highest Macro F1 score in the recorded model comparison.
- Accuracy alone can be misleading when dealing with imbalanced datasets.
- Minority failure classes require special attention during model evaluation.
- Data validation helps identify potential data quality issues.
- Drift monitoring helps identify changes in incoming data distributions.

## 10. Project Structure

```text
mlops-assignment-files/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── MLOps_Assignment_PredMaint_Sumayajit_Roy.ipynb
│
├── data/
│   ├── train.csv
│   ├── raw.csv
│   ├── current.csv
│   └── stress.csv
│
├── reports/
│   ├── drift_current.html
│   ├── drift_stress.html
│   └── shap_per_class.png
│
└── models/
    └── best_xgboost_model.pkl
```

## 11. How to Run the Project

**Step 1: Clone the repository**

```bash
git clone https://github.com/sumayajitroy/mlops-assignment-files.git
```

**Step 2: Navigate to the project directory**

```bash
cd mlops-assignment-files
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Open Jupyter Notebook**

```bash
jupyter notebook
```

Open the project notebook and execute the cells.

## 12. Conclusion

This project demonstrates an end-to-end MLOps workflow for predictive maintenance, integrating machine learning, data validation, experiment tracking, model explainability, and data drift monitoring.

It highlights the importance of building reliable and maintainable machine learning systems beyond model training.

---

**Author:** Sumayajit Roy

**GitHub:** https://github.com/sumayajitroy
