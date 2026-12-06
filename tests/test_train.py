import numpy as np
import pandas as pd

from churn import config, train


def make_train_df(n=50):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "Customer_ID": range(n),
        "crclscod": ["A"] * n,
        "months": rng.integers(6, 60, n).astype(float),
        "mou_Mean": np.where(rng.random(n) < 0.1, np.nan, rng.random(n) * 1000),
        "area": rng.choice(["NORTH", "SOUTH", None], n),
        "churn": [0, 1] * (n // 2),
    })


def test_model_predicts_probabilities_and_handles_unknown_category():
    train_df = make_train_df()
    X = train_df.drop(columns=[config.TARGET])
    y = train_df[config.TARGET]

    model = train.build_model(train_df)
    model.fit(X, y)

    new = X.head(3).copy()
    new["area"] = "NEVER_SEEN"
    proba = model.predict_proba(new)[:, 1]

    assert proba.shape == (3,)
    assert ((proba >= 0) & (proba <= 1)).all()