# Intelligent Customer Churn Prediction System

**Project 02/15 — Machine Learning Portfolio**  
*Classical Machine Learning · Supervised Binary Classification · Scikit-Learn · Streamlit*

---

## 1. Project Overview
The **Intelligent Customer Churn Prediction System** is an end-to-end supervised binary classification system that predicts whether a telecommunications customer is likely to churn (`Churn = Yes`) or remain retained (`Churn = No`). Building on Project 01 (*House Price Prediction*, a regression system using Linear Regression), this project demonstrates the transition from continuous regression to imbalanced binary classification, leak-free preprocessing pipelines, cross-validation model selection, and interactive business intelligence.

## 2. Problem Statement
Customer acquisition in subscription-based telecommunications is significantly more expensive than customer retention. Identifying at-risk customers *before* they cancel enables retention teams to intervene with targeted support or contract incentives.

## 3. Business Use Case
- **Retention Triage:** Prioritize outreach to customers with high predicted churn probabilities.
- **Driver Analysis:** Surface behavioral and account attributes (such as contract length, tenure, and support add-ons) strongly associated with churn.
- **Decision Support:** Balance the cost of false positives (unnecessary retention offers) against false negatives (missed churning customers) using probability thresholds and Recall/F1-focused evaluation.

## 4. Objectives
1. Acquire and validate the genuine IBM Telco Customer Churn dataset (`7,043` records, `21` columns).
2. Build a leak-free `ColumnTransformer` + `Pipeline` workflow fit exclusively on training data.
3. Train and compare three classification algorithms: **Logistic Regression**, **Decision Tree**, and **Random Forest**.
4. Select the best model via 5-fold Stratified Cross-Validation on training data before final evaluation on a held-out 20% test set.
5. Persist reproducible model pipelines with Joblib and serve them in a five-section Streamlit dashboard.
6. Validate data loading, preprocessing, training, persistence, and inference with automated `pytest` tests.

## 5. Dataset Source & Description
- **Dataset:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Reference:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) / [IBM Sample Data](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Records:** 7,043 customers (0 duplicate rows)
- **Target Variable:** `Churn` (`No`: 5,174 / 73.46%, `Yes`: 1,869 / 26.54%)
- **Features (19 predictive + 1 excluded ID):**
  - *Demographics:* `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  - *Services:* `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
  - *Account & Billing:* `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` (11 whitespace entries coerced to `NaN` and median-imputed)
  - *Excluded Identifier:* `customerID`

## 6. Machine Learning Concepts & Classification
Unlike regression (predicting a continuous price), **binary classification** estimates the probability $P(y = 1 \mid X)$ that an observation belongs to the positive class (`Churn = Yes`). Because 73.46% of customers are retained, accuracy alone is misleading—a model predicting `No` for everyone achieves 73.46% accuracy with 0% Recall. Evaluation therefore focuses on **Recall**, **Precision**, **F1-Score**, **Confusion Matrices**, and **ROC-AUC**.

## 7. Algorithms Implemented
1. **Logistic Regression** (`class_weight="balanced"`, `StandardScaler` on numerical features): Estimates churn probability via the sigmoid function over a linear combination of features.
2. **Decision Tree Classifier** (`max_depth=6`, `min_samples_leaf=20`, `class_weight="balanced"`): Learns regularized axis-aligned decision rules.
3. **Random Forest Classifier** (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=10`, `class_weight="balanced"`): Aggregates 200 bootstrap-sampled trees to reduce variance.

Further details: [docs/algorithms.md](docs/algorithms.md) · [docs/preprocessing.md](docs/preprocessing.md)

## 8. Actual Model Comparison Results
All models were trained on the same stratified 80% training split (`5,634` rows, `random_state=42`) and evaluated on the held-out 20% test split (`1,409` rows):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FP | FN | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.8414 | 293 | 289 | 81 | 746 |
| **Decision Tree** | 0.7402 | 0.5068 | 0.7941 | 0.6188 | 0.8343 | 297 | 289 | 77 | 746 |
| **Random Forest** | 0.7502 | 0.5195 | 0.7834 | 0.6247 | 0.8431 | 293 | 271 | 81 | 764 |

### Selected Model & Rationale
**Logistic Regression** was selected via **5-fold Stratified Cross-Validation on the training set** using a composite score (`0.40 * CV_F1 + 0.40 * CV_Recall + 0.20 * CV_ROC_AUC = 0.7412`). Selecting on training CV prevents test-set leakage while delivering strong Recall (`78.34%` on test), high ROC-AUC (`0.8414`), and transparent log-odds explanations for individual predictions.

## 9. Top Predictive Features
- **Logistic Regression (Standardized Log-Odds Coefficients):** `tenure` (`-1.137`, supports retention), `Contract_Two year` (`-0.779`, supports retention), `InternetService_Fiber optic` (`+0.717`, increases churn odds), `MonthlyCharges` (`-0.677`), `Contract_Month-to-month` (`+0.668`, increases churn odds).
- **Random Forest (Impurity Importance):** `Contract_Month-to-month` (`0.136`), `tenure` (`0.127`), `TotalCharges` (`0.082`), `Contract_Two year` (`0.080`), `OnlineSecurity_No` (`0.067`).

See [docs/model_interpretation.md](docs/model_interpretation.md) for the distinction between predictive importance, correlation, and causation.

## 10. System Architecture
```mermaid
flowchart TD
    A["IBM Telco Dataset (CSV)"] --> B["Validation & Cleaning (src/data_loader.py)"]
    B --> C["Stratified Split 80/20 (src/preprocessing.py)"]
    C --> D["ColumnTransformer (Fit on Train Only)"]
    D --> E["Training & 5-Fold CV Selection (src/train.py)"]
    E --> F["Test Evaluation (src/evaluate.py)"]
    F --> G["Joblib Pipelines + Metadata (models/)"]
    G --> H["Streamlit Dashboard (app.py)"]
    H --> I["Customer Prediction & Factors (src/predict.py)"]
```
Detailed diagram: [docs/architecture.md](docs/architecture.md)

## 11. Technology Stack
- **Language:** Python 3.12
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web App:** Streamlit
- **Testing:** Pytest

## 12. Repository Structure
```text
customer-churn-prediction/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── visualization.py
│   └── model_insights.py
├── tests/
│   ├── conftest.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   ├── test_prediction.py
│   └── test_model_persistence.py
├── docs/
│   ├── architecture.md
│   ├── preprocessing.md
│   ├── algorithms.md
│   ├── evaluation.md
│   └── model_interpretation.md
├── notebooks/
│   └── exploratory_analysis.ipynb
├── data/
├── models/
└── screenshots/
```

## 13. Setup & Execution

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Download & Validate Dataset
```bash
python -m src.data_loader
```
*(If offline, download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in `data/`.)*

### Train & Evaluate Models
```bash
python -m src.train
```

### Launch Streamlit Application
```bash
streamlit run app.py
```

### Run Automated Tests
```bash
pytest -v
```

## 14. Screenshots
Run the application locally (`streamlit run app.py`) and capture views of the five dashboard sections into `screenshots/` if desired for repository showcase.

## 15. Limitations & Future Improvements
- **Limitations:** Static cross-sectional snapshot without temporal usage logs; `class_weight="balanced"` trades lower Precision (~50%) for higher Recall (~78%).
- **Future Improvements:** Add probability calibration curves, cost-sensitive threshold optimization tailored to retention campaign budgets, and batch CSV scoring in the UI.

## 16. What I Learned
- Why accuracy fails on imbalanced classification problems and how Recall, F1-score, and ROC-AUC guide better business trade-offs.
- How to prevent data leakage strictly using scikit-learn `Pipeline` and `ColumnTransformer` fit only on training folds.
- How separating model selection (training CV) from final evaluation (held-out test set) produces honest generalization estimates.

## 17. License & Dataset Usage
This project's source code is licensed under the [MIT License](LICENSE). The IBM Telco Customer Churn dataset is third-party sample data provided by IBM for educational and analytical use and is not covered by this repository's MIT License.
