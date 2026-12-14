"""Shared modelling helpers: grouped split, pipeline factory, metrics, scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C


# --------------------------------------------------------------------------
# Split: StratifiedGroupKFold so near-duplicate groups never straddle splits
# --------------------------------------------------------------------------
def _pick_fold(folds, y: np.ndarray, target_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Of the candidate folds, take the one whose size and drone share are closest to
    the target. Uses only label COUNTS (never model scores), so it is not leakage."""
    base = y.mean()
    best, best_score = None, np.inf
    for rest, hold in folds:
        score = abs(len(hold) / len(y) - target_frac) + abs(y[hold].mean() - base)
        if score < best_score:
            best, best_score = (rest, hold), score
    return best


def make_splits(df: pd.DataFrame, seed: int = C.SEED) -> pd.Series:
    """Return a Series (index aligned with df) of 'train' / 'val' / 'test'.

    StratifiedGroupKFold keeps every near-duplicate group in ONE split. Large groups
    make folds uneven, so the most balanced fold is chosen for test, then for val.
    """
    y = (df["label"].values == C.POSITIVE).astype(int)
    groups = df["group_id"].values
    split = pd.Series("train", index=df.index, dtype=object)

    outer = StratifiedGroupKFold(n_splits=round(1 / C.TEST_FRACTION), shuffle=True, random_state=seed)
    rest_idx, test_idx = _pick_fold(list(outer.split(df, y, groups)), y, C.TEST_FRACTION)
    split.iloc[test_idx] = "test"

    inner = StratifiedGroupKFold(n_splits=round(1 / C.VAL_FRACTION), shuffle=True, random_state=seed + 1)
    tr_rel, val_rel = _pick_fold(list(inner.split(rest_idx, y[rest_idx], groups[rest_idx])),
                                 y[rest_idx], C.VAL_FRACTION)
    split.iloc[rest_idx[val_rel]] = "val"
    return split


# --------------------------------------------------------------------------
# Pipelines: identical preprocessing for every model
# --------------------------------------------------------------------------
def make_preprocessor(numeric: list[str]) -> ColumnTransformer:
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),   # fitted on train only
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, C.CAT_COLS)],
                             remainder="drop", sparse_threshold=0.0)


def candidate_models() -> list[dict]:
    """name, feature set, estimator, hyper-parameter grid (searched on VAL only)."""
    return [
        {"name": "baseline_majority", "kind": "baseline", "features": C.STATS_FEATURES,
         "est": DummyClassifier(strategy="most_frequent"), "grid": [{}]},
        {"name": "baseline_logreg_stats", "kind": "baseline", "features": C.STATS_FEATURES,
         "est": LogisticRegression(max_iter=2000),
         "grid": [{"clf__C": c} for c in (0.1, 1.0)]},
        {"name": "logreg_hog", "kind": "model", "features": C.NUMERIC_FEATURES,
         "est": LogisticRegression(max_iter=3000),
         "grid": [{"clf__C": c} for c in (0.01, 0.1, 1.0)]},
        {"name": "hgb_hog", "kind": "model", "features": C.NUMERIC_FEATURES,
         "est": HistGradientBoostingClassifier(random_state=C.SEED, max_iter=300),
         "grid": [{"clf__learning_rate": lr, "clf__max_leaf_nodes": ml}
                  for lr in (0.05, 0.1) for ml in (15, 31)]},
    ]


def build_pipeline(spec: dict) -> Pipeline:
    from sklearn.base import clone
    return Pipeline([("prep", make_preprocessor(spec["features"])), ("clf", clone(spec["est"]))])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def to_y(labels) -> np.ndarray:
    return (np.asarray(labels) == C.POSITIVE).astype(int)


def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    yhat = (p >= threshold).astype(int)
    out = {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
    }
    if len(np.unique(y)) == 2 and np.unique(p).size > 1:
        out["roc_auc"] = roc_auc_score(y, p)
        out["pr_auc"] = average_precision_score(y, p)
    else:
        out["roc_auc"] = 0.5
        out["pr_auc"] = float(y.mean())
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if np.unique(p).size == 1:          # constant scorer (majority baseline)
        return 0.5
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


# --------------------------------------------------------------------------
# Scoring helpers used by the dashboard and tests
# --------------------------------------------------------------------------
def predict_proba_drone(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    pipe = bundle["pipeline"]
    X = X.reindex(columns=bundle["feature_columns"])
    for c in bundle["numeric_columns"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X[C.CAT_COLS] = X[C.CAT_COLS].astype(object)
    classes = list(pipe.classes_)
    return pipe.predict_proba(X)[:, classes.index(1)]
