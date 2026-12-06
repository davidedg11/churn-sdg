import pandas as pd

from churn import data


def make_raw():
    return pd.DataFrame({
        "Customer_ID": [1, 2, 3, 4],
        "crclscod": ["A", "B2", "EA", "Z"],
        **{col: ["Y", "U", None, "Y"] for col in data.KID_COLS},
        "churn": [0, 1, 0, 1],
    })


def test_clean_extracts_credit_letter():
    out = data.clean(make_raw())
    assert out["credit_letter"].tolist() == ["A", "B", "E", "Z"]


def test_clean_converts_kids_to_binary():
    out = data.clean(make_raw())
    for col in data.KID_COLS:
        assert out[col].tolist() == [1, 0, 0, 1]


def test_clean_does_not_modify_input():
    raw = make_raw()
    data.clean(raw)
    assert "credit_letter" not in raw.columns
