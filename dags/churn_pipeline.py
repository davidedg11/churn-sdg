from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="churn_pipeline",
    schedule=None,
    start_date=datetime(2026, 12, 5),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    tags=["churn"],
)
def churn_pipeline():

    @task
    def prepare():
        from churn import data
        return data.prepare()

    @task
    def train(run_id=None):
        from churn import train as train_module
        return train_module.train(run_id=run_id)

    @task
    def evaluate(train_info, run_id=None):
        from churn import evaluate as evaluate_module
        return evaluate_module.evaluate(run_id=run_id, 
            mlflow_run_id=train_info["mlflow_run_id"])

    trained = train()
    prepare() >> trained
    evaluate(trained)

churn_pipeline()