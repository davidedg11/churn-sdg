import pickle

import pandas as pd
from sklearn.metrics import roc_auc_score
from datetime import datetime, timezone
import mlflow

from churn import config, data


def evaluate(run_id = None, mlflow_run_id=None):
    with open(config.MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    test_set = data.load_table("test")

    X_test = test_set.drop(columns=[config.TARGET])

    y_test = test_set[config.TARGET]
    proba_test = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, proba_test)

    print(f"Test ROC-AUC: {roc_auc:.4f}")

    record = pd.DataFrame([{
        "evaluated_at": datetime.now(timezone.utc),
        "run_id": run_id,
        "model_path": str(config.MODEL_PATH),
        "test_rows": len(test_set),
        "test_roc_auc": float(roc_auc),
    }])

    record.to_sql("metrics", data.get_engine(), if_exists="append", index=False)

    if mlflow_run_id:
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        with mlflow.start_run(run_id=mlflow_run_id):
            mlflow.log_metric("test_roc_auc", float(roc_auc))

    return {"test_roc_auc": float(roc_auc)}



