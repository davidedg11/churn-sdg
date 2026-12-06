from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn import config

DROP_COLS = [config.TARGET, config.ID_COL, "crclscod"]

def split_columns(df):
    """Separa i nomi delle colonne numeriche da quelli delle categoriche."""
    features = df.drop(columns=DROP_COLS, errors="ignore")
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    numeric = features.select_dtypes(include="number").columns.tolist()
    return numeric, categorical

def build_preprocessor(numeric, categorical, scale_numeric):
    """Preprocessing: per la logistica (scale_numeric=True) o per LightGBM (False)."""
    if scale_numeric:
        numeric_steps = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
    else:
        numeric_steps = "passthrough"

    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=100, sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", categorical_steps, categorical),
    ])