import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("CHURN_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_PATH = DATA_DIR / "dataset.csv"

TARGET = "churn"
ID_COL = "Customer_ID"
TEST_SIZE = 0.2
RANDOM_STATE = 42

DB_URL = os.getenv("CHURN_DB_URL", "postgresql+psycopg://churn:churn@localhost:5433/churn")

MODELS_DIR = Path(os.getenv("CHURN_MODELS_DIR", PROJECT_ROOT / "models"))
MODEL_PATH = MODELS_DIR / "model.pkl"

XGB_PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": RANDOM_STATE}

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")