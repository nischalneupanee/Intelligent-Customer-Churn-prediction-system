# Data Preprocessing Methodology

## Dataset Overview
- **Source:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Rows:** 7,043 customers
- **Columns:** 21 (1 identifier, 19 predictive features, 1 binary target `Churn`)
- **Target Distribution:** 5,174 Retained (`No`, 73.46%) vs. 1,869 Churned (`Yes`, 26.54%)

## Schema-Level Cleaning (`src/data_loader.py`)
1. **Identifier Removal:** `customerID` is excluded from model features in `prepare_features_and_target()` so models cannot memorize arbitrary IDs.
2. **`TotalCharges` Coercion:** In the raw CSV, 11 records (customers with `tenure == 0`) contain whitespace-only strings (`" "`) in `TotalCharges`. These are coerced to `NaN` and cast to `float64`.
3. **`SeniorCitizen` Normalization:** Raw integer values `0` and `1` are mapped to `"No"` and `"Yes"` for consistent categorical encoding and readable UI/chart labels.
4. **Duplicate Check:** Verified 0 exact duplicate rows and 0 duplicate `customerID` values.

## Leakage Prevention & Splitting (`src/preprocessing.py`)
- **Stratified Split:** `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` preserves the ~26.54% churn rate in both the training set (5,634 rows) and held-out test set (1,409 rows).
- **Fit-on-Train-Only Rule:** All imputers, scalers, and encoders live inside a scikit-learn `ColumnTransformer` embedded within each model's `Pipeline`. They are fit exclusively on `X_train` during cross-validation folds and final training, never on the full dataset.

## Feature Transformations
- **Numerical Features (`tenure`, `MonthlyCharges`, `TotalCharges`):**
  - `SimpleImputer(strategy="median")` handles the 11 missing `TotalCharges` values without sensitivity to outliers.
  - `StandardScaler()` is applied for Logistic Regression so gradient-based optimization converges reliably and coefficients are comparable in scale.
- **Categorical Features (16 attributes):**
  - `SimpleImputer(strategy="most_frequent")` guards against unexpected missing categories at inference time.
  - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` converts categories into binary indicator columns safely.

## Class Imbalance Handling
- Rather than synthesizing artificial records with SMOTE, all three classifiers use `class_weight="balanced"` during training. This reweights the loss function inversely proportional to class frequency on the training folds only, improving minority-class Recall without altering the underlying data distribution.
