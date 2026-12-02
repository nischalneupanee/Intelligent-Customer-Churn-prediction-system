# Model Evaluation & Selection

## Why Accuracy Alone Is Misleading
In the IBM Telco Customer Churn dataset, **73.46%** of customers are retained (`No`) and **26.54%** churn (`Yes`). A trivial classifier that always predicts `No` achieves 73.46% accuracy while failing to identify a single churning customer (`Recall = 0.00`).

For customer retention, missing a churning customer (**False Negative**) means losing recurring revenue, whereas flagging a loyal customer (**False Positive**) typically incurs the smaller cost of a retention outreach offer. Therefore, the evaluation pipeline prioritizes:
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — proportion of actual churners correctly identified.
- **Precision:** $\frac{TP}{TP + FP}$ — proportion of predicted churners who actually churned.
- **F1-Score:** Harmonic mean of Precision and Recall.
- **ROC-AUC:** Threshold-independent measure of how well the model ranks churners above retained customers.

## Model Selection Protocol (No Test-Set Leakage)
Model selection is performed exclusively via **5-fold Stratified Cross-Validation** on the 5,634-row training set using a composite score:
$$\text{Selection Score} = 0.40 \times \text{CV F1} + 0.40 \times \text{CV Recall} + 0.20 \times \text{CV ROC-AUC}$$

**Selected Model:** `Logistic Regression` (CV composite score: `0.7412`).

## Held-Out Test Set Results (1,409 Customers)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FP | FN | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Selected) | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.8414 | 293 | 289 | 81 | 746 |
| **Decision Tree** | 0.7402 | 0.5068 | 0.7941 | 0.6188 | 0.8343 | 297 | 289 | 77 | 746 |
| **Random Forest** | 0.7502 | 0.5195 | 0.7834 | 0.6247 | 0.8431 | 293 | 271 | 81 | 764 |

All three models generalize consistently from cross-validation to the held-out test set, achieving ~78–79% Recall and ~0.83–0.84 ROC-AUC.
