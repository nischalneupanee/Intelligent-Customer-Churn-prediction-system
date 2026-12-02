"""Centralized configuration and constants for the Intelligent Customer Churn Prediction System."""

from pathlib import Path

# Project directory layout (reproducible relative paths)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"

# Dataset configuration
DATASET_FILENAME: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATASET_PATH: Path = DATA_DIR / DATASET_FILENAME

# Official IBM Sample / Verified Public Mirror URLs for the Telco Customer Churn dataset
DATASET_SOURCES: list[str] = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]
DATASET_REFERENCE_URL: str = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"

# Model persistence paths
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH: Path = MODELS_DIR / "evaluation_results.json"

# Reproducibility & splitting
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

# Schema definitions
ID_COLUMN: str = "customerID"
TARGET_COLUMN: str = "Churn"
POSITIVE_LABEL: str = "Yes"
NEGATIVE_LABEL: str = "No"

NUMERICAL_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

# Note: SeniorCitizen is encoded as 0/1 in the raw IBM Telco dataset;
# we treat it as categorical (0/1 or No/Yes) or binary categorical.
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
EXPECTED_COLUMNS: list[str] = [ID_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]

# Model registry mapping display names to artifact filenames
MODEL_ARTIFACTS: dict[str, str] = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}
