# Credit Default Risk Predictor
A data-driven project to predict the probability of loan default using historical credit application data.  
The objective is to support risk-aware decision-making by identifying high-risk applicants early in the lending process.

# Overview
Credit default prediction is a core problem in financial risk management.  
This project builds an **end-to-end analytical pipeline** that processes raw loan application data, engineers relevant features, and trains predictive models to estimate default risk.

The focus is on:
- Data quality and preprocessing
- Interpretable baseline modeling
- Robust evaluation using appropriate risk metrics

# Dataset

- **Source:** Home Credit loan application dataset  
- **Scale:** 300,000+ loan applications  
- **Target Variable:** Loan default indicator  
- **Features:** Demographic, financial, and credit history attributes

# Approach

## 1. Data Exploration & Cleaning
- Identified missing values and outliers
- Analyzed class imbalance in default vs non-default cases
- Assessed feature distributions and correlations

## 2. Data Preprocessing
- Missing value imputation
- Categorical variable encoding
- Feature selection to improve signal quality and stability

## 3. Modeling
- Built a **baseline Logistic Regression model** for interpretability
- Trained ensemble models to improve predictive performance
- Compared models using standard classification metrics

## 4. Evaluation
Models were evaluated using:
- ROC–AUC
- Precision & Recall
- Confusion Matrix
Special emphasis was placed on **default detection accuracy**, given its higher business cost.

# Results

- Baseline Logistic Regression achieved **ROC–AUC ≈ 0.72**
- Ensemble models delivered a **15–20% lift in default detection**
- Improved separation between high-risk and low-risk applicants
These results demonstrate the effectiveness of structured preprocessing combined with model selection.

# Tech Stack

- **Programming:** Python  
- **Libraries:** Pandas, NumPy, scikit-learn  
- **Visualization:** Matplotlib  
- **Environment:** Jupyter Notebook  

## Repository Structure

```text
├── data/                   # Dataset files
├── notebooks/              # Jupyter notebooks
├── models/                 # Trained models (if saved)
├── Credit_Default_Risk_Predictor.ipynb
├── requirements.txt
└── README.md
