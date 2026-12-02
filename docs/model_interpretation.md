# Model Interpretation

## Global Feature Importance & Coefficients
- **Logistic Regression (`coef_`):** After standardizing numerical features and one-hot encoding categorical features, positive coefficients increase the log-odds of churn (`Churn = Yes`), while negative coefficients support retention (`Churn = No`).
  - Strongest positive churn indicators typically include `Contract_Month-to-month`, `InternetService_Fiber optic`, and `PaymentMethod_Electronic check`.
  - Strongest retention indicators typically include longer `tenure`, `Contract_Two year`, `OnlineSecurity_Yes`, and `TechSupport_Yes`.
- **Decision Tree & Random Forest (`feature_importances_`):** Measure total impurity (Gini) reduction attributable to each feature across tree splits. `tenure`, `MonthlyCharges`, `TotalCharges`, and `Contract_Month-to-month` consistently rank among the highest-importance predictors.

## Local Prediction Explanations
For individual predictions in the Streamlit app (`src/predict.py`), Logistic Regression computes exact per-feature log-odds contributions ($x_i \times \text{coef}_i$) for active customer attributes, showing which inputs pushed the estimate toward churn versus retention.

## Predictive Importance vs. Correlation vs. Causation
- **Predictive Importance** quantifies how useful a feature is for a model's classification boundary.
- **Correlation** measures pairwise linear association in historical data.
- **Causation** cannot be established from observational telecom records alone. For example, `Fiber optic` customers show higher churn in this dataset, which may reflect pricing, competitor availability, or unobserved service quality factors rather than fiber technology itself causing churn.
