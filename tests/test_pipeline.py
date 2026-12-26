import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUM_COLS = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate",
    "sttl", "dttl", "sload", "dload", "sinpkt", "dinpkt",
]
CAT_COLS = ["proto", "service", "state"]


def make_data(rows=100):
    rng = np.random.default_rng(42)
    data = {col: rng.uniform(1, 100, rows) for col in NUM_COLS}
    data["proto"] = rng.choice(["tcp", "udp"], rows)
    data["service"] = rng.choice(["http", "dns"], rows)
    data["state"] = rng.choice(["FIN", "CON"], rows)
    data["label"] = [1 if i % 4 == 0 else 0 for i in range(rows)]
    return pd.DataFrame(data)


def test_split():
    df = make_data(100)
    x_tv, x_test, y_tv, y_test = train_test_split(
        df[NUM_COLS + CAT_COLS], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=42
    )
    assert len(x_train) == 60
    assert len(x_val) == 20
    assert len(x_test) == 20


def test_pipeline_runs_with_missing_values():
    df = make_data(60)
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("model", XGBClassifier(n_estimators=5, eval_metric="logloss", random_state=42)),
    ])
    pipe.fit(df[NUM_COLS + CAT_COLS], df["label"])

    sample = df[NUM_COLS + CAT_COLS].iloc[:2].copy()
    sample.iloc[0, 0] = np.nan
    probs = pipe.predict_proba(sample)[:, 1]
    assert len(probs) == 2
    assert not np.isnan(probs).any()


def test_threshold():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    probs = np.array([0.85, 0.60, 0.20, 0.30, 0.45, 0.10])
    best_t = max(
        np.linspace(0.1, 0.9, 81),
        key=lambda t: f1_score(y_true, (probs >= t).astype(int), zero_division=0),
    )
    assert 0.1 <= best_t <= 0.9