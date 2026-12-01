"""Leakage-aware cross-sectional sales estimation (not time-series forecasting)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["Product type", "Price"]
TARGET = "Number of products sold"
SEED = 42

def validate_data(frame):
    required = ["SKU", *FEATURES, TARGET]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    data = frame[required].copy()
    for name in ["SKU", "Product type"]:
        data[name] = data[name].astype("string").str.strip()
        if data[name].isna().any() or data[name].eq("").any():
            raise ValueError(f"{name} must be non-empty")
    if data["SKU"].duplicated().any():
        raise ValueError("Duplicate SKUs require group-aware evaluation.")
    for name in ["Price", TARGET]:
        data[name] = pd.to_numeric(data[name], errors="coerce").astype(float)
        if not np.isfinite(data[name]).all() or (data[name] < 0).any():
            raise ValueError(f"{name} must be finite and non-negative")
    if len(data) < 20:
        raise ValueError("At least 20 distinct SKU rows are required.")
    return data

def make_pipeline(estimator):
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), ["Price"]),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Product type"]),
    ])
    return Pipeline([("preprocess", prep), ("model", estimator)])

def metrics(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
    }

@dataclass
class Evaluation:
    model: Pipeline
    selected_model: str
    cv_mae: dict
    test_metrics: dict
    baseline_metrics: dict
    train_skus: tuple
    test_skus: tuple

def evaluate(frame, seed=SEED):
    data = validate_data(frame)
    train, test = train_test_split(data, test_size=0.2, random_state=seed)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    candidates = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Ridge regression": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, random_state=seed, n_jobs=1
        ),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {
        name: float(-cross_val_score(
            make_pipeline(estimator), X_train, y_train,
            cv=cv, scoring="neg_mean_absolute_error", error_score="raise"
        ).mean())
        for name, estimator in candidates.items()
    }
    selected = min(scores, key=scores.get)
    model = make_pipeline(candidates[selected]).fit(X_train, y_train)
    baseline = make_pipeline(DummyRegressor(strategy="median")).fit(X_train, y_train)
    return Evaluation(
        model, selected, scores,
        metrics(y_test, model.predict(X_test)),
        metrics(y_test, baseline.predict(X_test)),
        tuple(train["SKU"]), tuple(test["SKU"]),
    )
