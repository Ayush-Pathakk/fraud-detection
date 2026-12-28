"""Data loading, cleaning, splitting and leakage checks.

Real dataset: "Credit Card Fraud Detection" (ULB / Worldline), columns
Time, V1..V28 (PCA components, anonymised), Amount, Class.
A clearly labelled synthetic fallback with the same schema is provided for
testing the pipeline only. Synthetic results are NOT real-world performance.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
DEFAULT_DATA_PATH = Path("data/creditcard.csv")

DOWNLOAD_INSTRUCTIONS = (
    "Real dataset not found. Download 'creditcard.csv' from "
    "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
    "(e.g. `kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip`) "
    f"and place it at {DEFAULT_DATA_PATH}."
)


def generate_synthetic(n_samples: int = 100_000, fraud_rate: float = 0.005,
                       seed: int = SEED) -> pd.DataFrame:
    """Synthetic data with the same schema as the real dataset (pipeline testing only)."""
    rng = np.random.default_rng(seed)
    n_fraud = max(int(round(n_samples * fraud_rate)), 10)
    y = np.zeros(n_samples, dtype=int)
    y[rng.choice(n_samples, n_fraud, replace=False)] = 1

    stds = np.linspace(1.8, 0.6, len(PCA_FEATURES))
    X = rng.normal(0.0, stds, size=(n_samples, len(PCA_FEATURES)))
    shifts = {"V1": -1.2, "V3": -1.5, "V4": 1.3, "V7": -0.8, "V10": -1.6,
              "V11": 1.2, "V12": -1.9, "V14": -2.2, "V16": -1.0, "V17": -1.1}
    # 25% of frauds are "subtle" (weak shift) so classes genuinely overlap.
    strength = np.where(rng.random(n_samples) < 0.25, 0.3, 1.0)
    for name, shift in shifts.items():
        j = PCA_FEATURES.index(name)
        X[:, j] += y * strength * shift

    amount = np.where(y == 1,
                      rng.lognormal(3.9, 1.6, n_samples),
                      rng.lognormal(3.5, 1.3, n_samples)).round(2)
    time = np.sort(rng.uniform(0, 172_800, n_samples)).round(0)
    df = pd.DataFrame(X, columns=PCA_FEATURES)
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df[TARGET] = y
    # Exercise cleaning code: a few missing values and exact duplicates.
    legit_idx = np.flatnonzero(y == 0)
    df.loc[rng.choice(legit_idx, 30, replace=False), "V2"] = np.nan
    dups = df.iloc[rng.choice(legit_idx, 50, replace=False)]
    df = pd.concat([df, dups], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_data(path: str | Path | None = None, source: str = "auto",
              n_synthetic: int = 100_000, fraud_rate: float = 0.005,
              seed: int = SEED) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, label) where label is 'real' or 'synthetic'."""
    path = Path(path) if path else DEFAULT_DATA_PATH
    if source not in {"auto", "real", "synthetic"}:
        raise ValueError("source must be 'auto', 'real' or 'synthetic'")
    if source == "synthetic" or (source == "auto" and not path.exists()):
        if source == "auto":
            warnings.warn(f"{DOWNLOAD_INSTRUCTIONS} Falling back to SYNTHETIC data; "
                          "results are NOT real-world performance.", stacklevel=2)
        return generate_synthetic(n_synthetic, fraud_rate, seed), "synthetic"
    if not path.exists():
        raise FileNotFoundError(DOWNLOAD_INSTRUCTIONS)
    df = pd.read_csv(path)
    missing = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df[RAW_FEATURES + [TARGET]], "real"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows without a valid label and exact duplicates.

    Missing *feature* values are kept and imputed inside the sklearn Pipeline
    (median fitted on training data only), which avoids leakage.
    """
    n0 = len(df)
    df = df[df[TARGET].isin([0, 1])].copy()
    n_bad_label = n0 - len(df)
    df[TARGET] = df[TARGET].astype(int)
    n1 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report = {
        "rows_raw": int(n0),
        "rows_dropped_invalid_label": int(n_bad_label),
        "rows_dropped_duplicates": int(n1 - len(df)),
        "rows_clean": int(len(df)),
        "missing_feature_values": int(df[RAW_FEATURES].isna().sum().sum()),
    }
    return df, report


def imbalance_summary(df: pd.DataFrame) -> dict:
    n_fraud = int(df[TARGET].sum())
    n = len(df)
    return {"n": n, "n_fraud": n_fraud, "fraud_rate": n_fraud / n,
            "imbalance_ratio": (n - n_fraud) / max(n_fraud, 1)}


def split(df: pd.DataFrame, seed: int = SEED, val_size: float = 0.2,
          test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation/test split (default 60/20/20)."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df[TARGET],
                                       random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val,
                                  stratify=train_val[TARGET], random_state=seed)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[RAW_FEATURES].copy(), df[TARGET].copy()


def _row_hashes(df: pd.DataFrame) -> set[int]:
    return set(pd.util.hash_pandas_object(df[RAW_FEATURES], index=False).tolist())


def check_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Raise if any identical feature row appears in more than one split."""
    h = {"train": _row_hashes(train), "val": _row_hashes(val), "test": _row_hashes(test)}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = h[a] & h[b]
        if overlap:
            raise ValueError(f"Data leakage: {len(overlap)} identical rows in {a} and {b}")
