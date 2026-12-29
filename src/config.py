"""Paths and settings shared by the whole project."""

from pathlib import Path

# This file is <project>/src/config.py, so the project folder is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# One fixed seed, so random steps (such as the train/test split) are repeatable.
RANDOM_STATE = 42

CLEAN_CSV = PROCESSED_DIR / "customers_clean.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

# Share of customers held back for the final evaluation.
TEST_SIZE = 0.20

DATABASE = PROCESSED_DIR / "telco.db"
SQL_DIR = PROJECT_ROOT / "sql"
SQL_RESULTS_DIR = PROJECT_ROOT / "reports" / "sql_results"

SEGMENTS_CSV = PROCESSED_DIR / "customer_segments.csv"
SEGMENT_CHOICE_CSV = PROJECT_ROOT / "reports" / "segment_choice.csv"

BASELINE_RESULTS_CSV = PROJECT_ROOT / "reports" / "baseline_results.csv"

# Share of customers the manager can contact, used to score every model.
CONTACT_SHARE = 0.10

MODEL_RESULTS_CSV = PROJECT_ROOT / "reports" / "model_results.csv"
CV_PREDICTIONS_CSV = PROCESSED_DIR / "cv_predictions.csv"

FINAL_MODEL = PROCESSED_DIR / "final_model.joblib"
TEST_PREDICTIONS_CSV = PROCESSED_DIR / "test_predictions.csv"
TEST_RESULTS_CSV = PROJECT_ROOT / "reports" / "test_results.csv"

CONTACT_LIST_CSV = PROCESSED_DIR / "contact_list.csv"
SCORED_CUSTOMERS_CSV = PROCESSED_DIR / "scored_customers.csv"

POWER_BI_DIR = PROCESSED_DIR / "power_bi"
