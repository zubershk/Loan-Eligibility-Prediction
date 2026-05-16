<div align="center">
  
# Loan Eligibility Prediction Pipeline
**A complete, end-to-end Machine Learning pipeline automating banking loan approvals using a Support Vector Classifier (SVC).**

</div>

## Table of Contents
- [Overview](#overview)
- [Dataset Details](#dataset-details)
- [Project Workflow](#project-workflow)
  - [1. Data Exploration & Visualization](#1-data-exploration--visualization)
  - [2. Data Preprocessing](#2-data-preprocessing)
  - [3. Splitting & Scaling (Best Practices)](#3-splitting--scaling-best-practices)
  - [4. Model Training](#4-model-training)
- [Results](#results)
- [Repository Structure](#repository-structure)

---

## Overview
This repository contains a full Machine Learning workflow designed to predict whether a customer is eligible for a loan based on demographics and financial history. The pipeline demonstrates data visualization, missing value imputation, label encoding, oversampling techniques to handle class imbalance, and Support Vector Machine (SVM) classification.

---

## Dataset Details
The dataset (`loan_data.csv`) contains historical customer details alongside the target variable `Loan_Status` (Approved `Y` or Rejected `N`).

**Key Features Include:**
- **Demographics:** `Gender`, `Married`, `Dependents`, `Education`
- **Financials:** `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Credit_History`
- **Other:** `Self_Employed`, `Loan_Amount_Term`, `Property_Area`

---

## Project Workflow

### 1. Data Exploration & Visualization
Initial exploratory data analysis (EDA) uncovers class imbalance (many more approved loans than rejected ones) and feature distributions.

<div align="center">
  <img src="./plot_0.png" width="400" alt="Loan Status Distribution" />
  <br><em>Figure 1: Loan Status Distribution</em>
</div>

<br>

<div align="center">
  <img src="./plot_1.png" width="800" alt="Gender and Marital Status Countplots" />
  <br><em>Figure 2: Categorical Features Analysis</em>
</div>

<br>

<div align="center">
  <img src="./plot_2.png" width="800" alt="Income and Loan Amount Distribution" />
  <br><em>Figure 3: Continuous Features Distribution</em>
</div>


### 2. Data Preprocessing
- **Missing Values:** Imputed categorical columns using the mode and numerical columns using the mean.
- **Label Encoding:** Transformed textual categories (e.g., Male/Female, Y/N) into machine-readable integers.
- **Handling Imbalance:** Used `RandomOverSampler` from the `imblearn` library to duplicate minority class samples, preventing the model from becoming biased toward approved loans.
- **Correlation Analysis:** Analyzed collinearity between encoded features.

<div align="center">
  <img src="./plot_4.png" width="500" alt="Correlation Heatmap" />
  <br><em>Figure 4: Feature Correlation Heatmap</em>
</div>

### 3. Splitting & Scaling (Best Practices)
- **Train-Test Split:** The dataset is split into an 80% training set and a 20% holdout testing set.
- **Feature Scaling:** `StandardScaler` normalizes financial columns so variables with larger ranges don't dominate the model. 
> **Best Practice Note:** The codebase has been optimized so that scaling is strictly performed *after* the train-test split, fitting the scaler only on the training data. This prevents **Data Leakage**, ensuring the model doesn't get a "sneak peek" at the testing data distribution.

### 4. Model Training
A **Support Vector Classifier (SVC)** utilizing an RBF kernel is trained on the scaled and balanced dataset. 

```python
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

model = SVC(kernel='rbf', random_state=42)
model.fit(X_train_resampled, Y_train_resampled)
```

---

## Results
The Support Vector Classifier successfully learns the patterns from the customer profiles. The model is evaluated on the holdout test set using accuracy and ROC-AUC metrics.

<div align="center">
  <img src="./plot_5.png" width="400" alt="Confusion Matrix" />
  <br><em>Figure 5: Final Model Confusion Matrix</em>
</div>

---

## Repository Structure

```text
├── Loan_Eligibility_prediction_using_Machine_Learning_Models_in_Python.ipynb   # Main Jupyter Notebook
├── loan_data.csv           # Original Dataset
├── plot_0.png - plot_5.png # Exported Visualizations
└── README.md               # Project Documentation
```
