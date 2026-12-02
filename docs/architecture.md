# System Architecture — Intelligent Customer Churn Prediction System

## End-to-End Machine Learning & Prediction Pipeline

This system follows a modular architecture that separates data ingestion, preprocessing, model training, evaluation, persistence, and interactive serving.

```mermaid
flowchart TD
    A["IBM Telco Customer Churn Dataset (CSV)"] --> B["Data Validation & Cleaning (src/data_loader.py)"]
    B --> C["Feature/Target Separation & Stratified Split (src/preprocessing.py)"]
    C --> D["Preprocessing ColumnTransformer (Fit on Train Only)"]
    D --> E["Model Training & 5-Fold CV Selection (src/train.py)"]
    E --> F["Held-Out Test Evaluation (src/evaluate.py)"]
    F --> G["Best Model Selection (Logistic Regression)"]
    G --> H["Model Persistence via Joblib + JSON Metadata (models/)"]
    H --> I["Streamlit Web Application (app.py)"]
    I --> J["Customer Churn Prediction & Explanation (src/predict.py)"]
```

## Real-Time Inference Flow

When a user submits customer attributes in Section D of `app.py`:

```mermaid
flowchart LR
    U["Customer Input Form"] --> V["Input Validation (validate_customer_input)"]
    V --> P["Saved Preprocessing Pipeline (ColumnTransformer)"]
    P --> M["Selected Trained Model (Logistic Regression)"]
    M --> PR["Churn & Retention Probabilities"]
    M --> EX["Log-Odds Feature Contributions (x * coef)"]
```

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `src/config.py` | Relative paths, schema column lists, random seed (`42`), and model registry. |
| `src/data_loader.py` | Dataset download, schema validation, duplicate checks, and `TotalCharges` coercion. |
| `src/preprocessing.py` | Target encoding, stratified 80/20 split, and `ColumnTransformer` factory. |
| `src/train.py` | 5-fold Stratified CV model selection, full-train fitting, and Joblib/JSON persistence. |
| `src/evaluate.py` | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, and threshold tradeoffs. |
| `src/predict.py` | Independent model loading, input validation, probability inference, and local explanations. |
| `src/model_insights.py` | Global feature importance and linear coefficient extraction. |
| `src/visualization.py` | Matplotlib and Seaborn charts for EDA, ROC curves, confusion matrices, and importances. |
| `app.py` | Five-section Streamlit BI and ML prediction dashboard. |
