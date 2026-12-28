"""Feature engineering + sklearn Pipeline construction.

All fitted steps (imputer, scaler) live inside the Pipeline, so they are fit on
training data only. `Time` (seconds since the first transaction) is NOT used raw:
it is a dataset-specific counter that would not generalise, so only the
time-of-day (cyclic) is kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data import PCA_FEATURES, RAW_FEATURES

FEATURE_NAMES = [*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"]


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Raw columns -> model features. Does not mutate the input."""
    missing = set(RAW_FEATURES) - set(X.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    out = X[RAW_FEATURES].copy()
    hour = (out["Time"] % 86_400) / 3_600.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    return out[FEATURE_NAMES]


def build_pipeline(classifier: BaseEstimator) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", classifier),
    ])


def transform_features(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every step except the classifier; return a named DataFrame (for SHAP)."""
    Z = pipeline[:-1].transform(X)
    return pd.DataFrame(Z, columns=FEATURE_NAMES, index=X.index)
