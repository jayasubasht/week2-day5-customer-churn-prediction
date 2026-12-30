\# Customer Churn Prediction – Final Report



\## 1. Project Overview

Developed a Machine Learning model to predict whether a telecom customer is likely to leave the company.



\## 2. Dataset

\- Dataset: IBM Telco Customer Churn

\- Total customers: 7,043

\- Training samples: 5,634

\- Testing samples: 1,409

\- Churn rate: Approximately 26.5%



\## 3. Data Processing and Feature Engineering

\- Handled missing TotalCharges values using median imputation.

\- Removed customerID from model features.

\- Created five new features:

&#x20; - tenure\_group

&#x20; - avg\_monthly\_spend

&#x20; - service\_count

&#x20; - has\_family

&#x20; - is\_month\_to\_month

\- Used ColumnTransformer and Pipeline for preprocessing.



\## 4. Models Compared

\- Logistic Regression

\- Random Forest

\- XGBoost



XGBoost achieved the best cross-validation ROC-AUC score of 0.8482 and was selected as the final model.



\## 5. Final Test Results

\- ROC-AUC: 0.8448

\- F1-score: 0.6275

\- Selected threshold: 0.5419

\- Churn recall: Approximately 74%



The model correctly identified 278 out of 374 actual churn customers.



\## 6. Important Business Insights

\- Month-to-month contract customers show higher churn risk.

\- Fiber optic internet customers show an important churn pattern.

\- Customers without online security may need better service engagement.

\- Longer-term contracts are associated with different churn behaviour.



\## 7. Deliverables

\- Trained model: customer\_churn\_model.pkl

\- Prediction script: src/predict\_new.py

\- Sample input: data/new\_customers\_sample.csv

\- Prediction output: predictions.csv

\- EDA charts and ROC curve saved in reports.



\## 8. Conclusion

The XGBoost model provides useful customer churn predictions. The business can use these predictions to identify high-risk customers and plan targeted retention campaigns.

