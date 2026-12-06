import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine


from churn import config

KID_COLS = ["kid0_2", "kid3_5", "kid6_10", "kid11_15", "kid16_17"]


def load_raw(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Legge il CSV grezzo (separatore ';', decimali con la virgola)."""
    return pd.read_csv(path, sep=";", decimal=",")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Correzioni riga per riga emerse dall'EDA."""
    df = df.copy()
    df["credit_letter"] = df["crclscod"].str[0]
    for col in KID_COLS:
        df[col] = (df[col] == "Y").astype(int)
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train/test stratificato sul target."""
    train, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def get_engine():
    return create_engine(config.DB_URL)


def save_table(df, name):
    df.to_sql(name, get_engine(), if_exists="replace", index=False, chunksize=5_000)


def load_table(name):
    return pd.read_sql_query(f'SELECT * FROM "{name}"', get_engine())


def prepare():
    df = clean(load_raw())
    train, test = split(df)
    save_table(train, "train")
    save_table(test, "test")
    return {"train_rows": len(train), "test_rows": len(test)}