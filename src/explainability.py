"""SHAP explanations (global + per-prediction) for the base (uncalibrated) model.

Calibration is a monotonic mapping of the model score, so explaining the base
model's raw output (log-odds for Logistic Regression, probability for Random
Forest) tells which features push risk up or down. SHAP magnitudes are therefore
in the base model's units, not in calibrated-probability points.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.preprocessing import FEATURE_NAMES, engineer_features, transform_features


def build_explainer(base_pipeline, background: pd.DataFrame):
    clf = base_pipeline.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        return shap.LinearExplainer(clf, background.values)
    if isinstance(clf, RandomForestClassifier):
        return shap.TreeExplainer(clf)
    raise TypeError(f"No SHAP explainer configured for {type(clf).__name__}")


def _class1(values):
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


def _base_value(explainer) -> float:
    ev = np.asarray(explainer.expected_value).ravel()
    return float(ev[-1])


def shap_values(explainer, Z: pd.DataFrame) -> np.ndarray:
    return _class1(explainer.shap_values(Z.values))


def global_importance(sv: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"feature": FEATURE_NAMES, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_instance(explainer, base_pipeline, X_row: pd.DataFrame, top_k: int = 5) -> dict:
    """Plain-language explanation for a single raw transaction row."""
    Z = transform_features(base_pipeline, X_row)
    sv = shap_values(explainer, Z)[0]
    shown = engineer_features(X_row).iloc[0]      # un-scaled values, easier to read
    order = np.argsort(-np.abs(sv))[:top_k]
    factors = [{
        "feature": FEATURE_NAMES[i],
        "value": round(float(shown.iloc[i]), 4),
        "effect": "increases fraud risk" if sv[i] > 0 else "decreases fraud risk",
        "shap_value": round(float(sv[i]), 4),
    } for i in order]
    up = [f["feature"] for f in factors if f["shap_value"] > 0]
    down = [f["feature"] for f in factors if f["shap_value"] <= 0]
    parts = []
    if up:
        parts.append("pushing risk UP: " + ", ".join(up))
    if down:
        parts.append("pulling risk DOWN: " + ", ".join(down))
    summary = ("Most influential features - " + "; ".join(parts) +
               ". (V1-V28 are anonymised components.)")
    return {"summary": summary, "top_factors": factors}


def save_global_plots(sv: np.ndarray, Z: pd.DataFrame, out_dir) -> None:
    for kind, name in (("bar", "shap_global_importance.png"), ("dot", "shap_beeswarm.png")):
        plt.figure()
        shap.summary_plot(sv, Z, plot_type=kind, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(f"{out_dir}/{name}", dpi=130, bbox_inches="tight")
        plt.close("all")


def save_local_plot(explainer, sv_row: np.ndarray, z_row: pd.Series, path, title: str) -> None:
    exp = shap.Explanation(values=sv_row, base_values=_base_value(explainer),
                           data=z_row.values, feature_names=FEATURE_NAMES)
    plt.figure()
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title(title, fontsize=10)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close("all")
