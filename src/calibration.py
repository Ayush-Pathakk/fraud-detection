"""Probability calibration (cross-fitted on the TRAINING set only).

CalibratedClassifierCV(cv=StratifiedKFold) fits the calibrator on out-of-fold
predictions of the training data, so neither validation nor test data is used.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from src.data import SEED


def calibrate(pipeline, X_train, y_train, method: str = "sigmoid", cv: int = 5,
              seed: int = SEED) -> CalibratedClassifierCV:
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("method must be 'sigmoid' or 'isotonic'")
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    cal = CalibratedClassifierCV(estimator=clone(pipeline), method=method, cv=folds)
    return cal.fit(X_train, y_train)


def calibration_table(y_true, probs: dict[str, np.ndarray]) -> pd.DataFrame:
    y = np.asarray(y_true)
    rows = [{"variant": k, "brier": brier_score_loss(y, p),
             "mean_predicted_prob": float(np.mean(p)),
             "observed_fraud_rate": float(y.mean())} for k, p in probs.items()]
    return pd.DataFrame(rows)


def plot_reliability(y_true, probs: dict[str, np.ndarray], path, n_bins: int = 10,
                     title: str = "Reliability diagram (validation)") -> None:
    """Quantile bins (fraud is rare); linear and log-log panels."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, log in zip(axes, (False, True)):
        for label, p in probs.items():
            frac, mean_pred = calibration_curve(y_true, p, n_bins=n_bins, strategy="quantile")
            if log:
                keep = (frac > 0) & (mean_pred > 0)
                frac, mean_pred = frac[keep], mean_pred[keep]
            ax.plot(mean_pred, frac, marker="o", label=label)
        ax.plot([1e-4 if log else 0, 1], [1e-4 if log else 0, 1], "k--", label="perfect")
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraud rate")
        ax.set_title(("log-log" if log else "linear") + " scale")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
