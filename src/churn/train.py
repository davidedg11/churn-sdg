import pickle

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn

from churn import config, data, features


def build_model(train_df):
    numeric, categorical = features.split_columns(train_df)
    return Pipeline([
        ("prep", features.build_preprocessor(numeric, categorical, scale_numeric=False)),
        ("model", XGBClassifier(**config.XGB_PARAMS, n_jobs=-1)),
    ])


def train(run_id=None):
    train_df = data.load_table("train")
    X = train_df.drop(columns=[config.TARGET])
    y = train_df[config.TARGET]

    model = build_model(train_df)
    model.fit(X, y)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("churn")
    with mlflow.start_run(run_name="airflow_pipeline") as mlflow_run:
        mlflow.set_tag("airflow_run_id", run_id)
        mlflow.log_params(config.XGB_PARAMS)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.sklearn.log_model(model, name="model", registered_model_name="churn_xgb", serialization_format="pickle")
        
    return {"model_path": str(config.MODEL_PATH), "mlflow_run_id": mlflow_run.info.run_id}