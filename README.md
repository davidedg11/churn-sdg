# Telecom Churn Prediction — Technical Test

Predict which customers of a telecom operator will churn **31–60 days after the observation date**, explain what drives the prediction, and turn it into retention actions. The training and evaluation workflow runs as an automated, reproducible pipeline (Airflow + Postgres + MLflow in Docker).

## Results at a glance

|                                                 | Value                                          |
| ----------------------------------------------- | ---------------------------------------------- |
| Final model                                     | XGBoost inside a scikit-learn `Pipeline`       |
| Cross-validation ROC-AUC (5 folds, train set)   | **0.697 ± 0.005**                              |
| Hold-out test ROC-AUC (20%, used once)          | **0.696** (Airflow pipeline, Linux container)  |
| Precision on top 10% riskiest customers         | **79%** (lift 1.6× vs random, balanced sample) |
| Expected precision at a realistic 2% churn rate | **~7%** (lift ~3.6×)                           |

**Why ROC-AUC:** the dataset is artificially balanced (≈50% churners) while real monthly churn is around 1–3%. ROC-AUC depends only on the true/false positive rates, not on class prevalence, so it transfers to production. Precision and accuracy do not, and predicted probabilities would need recalibration before use as real risk estimates.

**Main churn drivers (SHAP):**

- **Handset age (`eqpdays`):** risk jumps once the phone is ~11 months old (end of the annual contract/upgrade cycle).
- **Tenure (`months`):** peak risk at 11–12 months, lower before (contract lock-in) and after (loyal customers).
- **Usage level and trend (`mou_Mean`, `change_mou`):** very low or falling usage strongly increases risk; missing current-month usage (likely suspended lines) is the strongest single signal.
- **Handset price, household size, dropped calls** contribute with smaller effects.

**Business recommendations:**

1. Proactive retention campaign at months 9–10 of the contract, before the risk window opens.
2. Handset upgrade offers tied to a 12–24 month renewal for customers with phones older than ~10 months.
3. Monitor usage drops month over month and trigger an immediate contact when usage disappears.
4. Prioritise contacts by **risk × customer value**, and validate every action with an A/B test (an uplift model is the natural next step).

## Architecture

```
                         Docker Compose (local)
 ┌──────────────────────────────────────────────────────────────────┐
 │  Airflow                                      MLflow              │
 │  DAG churn_pipeline                    tracking + Model Registry  │
 │   prepare ──► train ──► evaluate  ───────────►  ▲                 │
 │      │          │          │                    │                 │
 │      ▼          ▼          ▼                    │                 │
 │  Postgres:    db "churn" (train, test, metrics) │ db "mlflow"     │
 │               db "airflow" (Airflow metadata)   │                 │
 │                 models/model.pkl  (bind mount)  ./mlruns          │
 └──────────────────────────────────────────────────────────────────┘
```

| Task       | What it does                                                                                                                           |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `prepare`  | Reads `data/dataset.csv`, applies row-wise cleaning, stratified 80/20 split, writes `train` and `test` tables to Postgres              |
| `train`    | Trains the Pipeline on `train`, saves `models/model.pkl`, logs parameters and model to MLflow (new `churn_xgb` version)                |
| `evaluate` | Loads the pickle, scores the `test` table, prints the ROC-AUC in the task log, appends it to the `metrics` table and to the MLflow run |

## Repository structure

```
churn-sdg/
├── dags/churn_pipeline.py      # thin DAG: calls functions in src/churn
├── src/churn/
│   ├── config.py               # paths, DB/MLflow URLs (env-overridable), hyperparameters
│   ├── data.py                 # load, clean, split, Postgres I/O, prepare()
│   ├── features.py             # ColumnTransformer (imputation + one-hot)
│   ├── train.py                # build_model(), train()
│   └── evaluate.py             # evaluate()
├── notebooks/
│   ├── 01_eda.ipynb            # exploratory analysis and conclusions
│   └── 02_modeling.ipynb       # model comparison, SHAP, threshold analysis
├── tests/                      # pytest unit tests on synthetic data
├── docker/airflow/             # Airflow image with pinned ML libraries
├── docker/mlflow/              # MLflow image with Postgres driver
├── postgres/init/              # creates the mlflow and churn databases/users
├── docker-compose.yaml
└── pyproject.toml
```

## How to run

**Prerequisites:** Docker Desktop, the dataset (not included).

1. Put `dataset.csv` and `data_descriptions.csv` in `data/`.
2. Create a `.env` file in the project root:
   ```
   AIRFLOW_UID=<output of: id -u>
   FERNET_KEY=<output of: python -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())'>
   ```
3. Build and start everything:
   ```bash
   docker compose up -d --build
   ```
4. Open Airflow at http://localhost:8080 (user `airflow` / password `airflow`), unpause **`churn_pipeline`** and trigger it (~3–4 minutes).
5. Check the results:
   - **Airflow:** task `evaluate` → Logs → `Test ROC-AUC: 0.6957`
   - **MLflow:** http://localhost:5001 → experiment `churn` → run `airflow_pipeline`, model `churn_xgb`
   - **Postgres:**
     ```bash
     docker compose exec postgres psql -U churn -d churn -c 'SELECT evaluated_at, run_id, test_roc_auc FROM metrics ORDER BY evaluated_at;'
     ```

## Local development and tests

```bash
conda create -n churn python=3.13 -y && conda activate churn
pip install -e . pandas scikit-learn==1.9.1 xgboost==3.4.1 shap mlflow sqlalchemy "psycopg[binary]" pytest
pytest -v
```

Tests use small synthetic DataFrames, so they need neither the confidential data nor Postgres. The end-to-end integration is covered by the DAG itself.

## Design decisions

- **Logic in `src/`, orchestration in `dags/`:** the DAG only calls tested Python functions, which also run from a notebook without Airflow.
- **Idempotent tasks:** `train`/`test` tables are replaced on every run, so retries never duplicate data; `metrics` is append-only by design (run history).
- **Reproducibility:** fixed seeds (split and XGBoost), pinned library versions, same Python (3.13) in the container. Results are identical run to run in the same environment (macOS vs Linux builds differ by 0.0015 AUC, well within CV noise).
- **Lightweight stack for an 8 GB laptop:** LocalExecutor instead of Celery/Redis; one Postgres instance with three databases, each with its own user.
- **Pickle format** for the model as requested (internally produced, trusted); MLflow 3 defaults to the safer `skops` format for third-party models.

## Limitations and next steps

- Probabilities are calibrated on a balanced sample: recalibrate on the real churn rate before using them as risk scores.
- Hyperparameters were not extensively tuned (XGBoost and LightGBM were tied within CV noise, suggesting the data is the limit): a randomized search or Optuna tracked in MLflow is the next step.
- Monitoring: track input drift and the `metrics` table over time, and retrain on a schedule or when performance drops.
- A/B tests to target customers who can actually be retained, not just those likely to leave.
