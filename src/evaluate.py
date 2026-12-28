"""Metrics, plots and report writing. PR-AUC (average precision) is the primary metric."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)


def recall_at_fpr(y_true, scores, target_fpr: float = 0.01) -> float:
    """Highest recall achievable while keeping the false-positive rate <= target."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= target_fpr].max())


def best_f1_threshold(y_true, scores) -> float:
    precision, recall, thr = precision_recall_curve(y_true, scores)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    return float(thr[int(np.argmax(f1))])


def evaluate_scores(y_true, scores, threshold: float, fpr_target: float = 0.01) -> dict:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        f"recall_at_{fpr_target:.0%}_fpr": recall_at_fpr(y, scores, fpr_target),
        "threshold": float(threshold),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_pr_curves(y_true, scores: dict, path, title="Precision-Recall curves (test)") -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y_true, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y_true, s):.3f})")
    ax.axhline(np.mean(y_true), color="gray", ls="--", label="no-skill (prevalence)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion_matrices(cms: dict, path, title="Confusion matrices (test, val-tuned F1 threshold)"):
    fig, axes = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (name, (tn, fp, fn, tp)) in zip(axes, cms.items()):
        sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax,
                    xticklabels=["pred legit", "pred fraud"], yticklabels=["legit", "fraud"])
        ax.set_title(name, fontsize=9)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_cost_curve(curve: pd.DataFrame, default_cost: float, opt_threshold: float,
                    opt_cost: float, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(curve["threshold"], curve["total_cost"])
    ax.scatter([0.5], [default_cost], color="red", zorder=3, label="default 0.5")
    ax.scatter([opt_threshold], [opt_cost], color="green", zorder=3, label="optimised")
    ax.set_xscale("log"); ax.set_xlabel("Binary threshold (log scale)")
    ax.set_ylabel("Total estimated cost (validation)")
    ax.set_title("Cost vs threshold (binary APPROVE/BLOCK)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_report(ctx: dict, path) -> None:
    m = ctx["meta"]
    banner = ""
    if m["data_source"] == "synthetic":
        banner = ("> **WARNING - SYNTHETIC DATA.** Every number below comes from a generated "
                  "dataset used only to test the pipeline. They are NOT real-world fraud "
                  "performance. Re-run with the real dataset (see README).\n\n")
    ev = ctx["evaluation"]
    cols = [c for c in ev.columns if c not in ("tn", "fp", "fn", "tp")]
    parts = [
        "# Evaluation report\n", banner,
        f"Model version: `{m['model_version']}` | deployed model: **{m['model_name']}** "
        f"({m['calibration_method']} calibration) | seed {m['seed']} | data: {m['data_source']}\n",
        "## 1. Data\n", md_table(pd.DataFrame([ctx["data_summary"]]), ".5f"), "\n",
        "Splits (stratified 60/20/20): " + ", ".join(
            f"{k}={v['n']} rows / {v['n_fraud']} fraud" for k, v in ctx["splits"].items()) + "\n",
        "## 2. Model comparison\n",
        "Thresholds for precision/recall/F1 are the F1-optimal thresholds chosen on "
        "**validation**; the same threshold is then applied to test. The model was selected "
        "on validation PR-AUC before test results were inspected.\n",
        md_table(ev[cols]), "\n",
        "Confusion-matrix counts (tn/fp/fn/tp) are in `model_comparison.csv`.\n",
        "## 3. Calibration (validation)\n",
        "Calibration is cross-fitted on the training set only (no validation/test leakage); "
        "method chosen per model by validation Brier score.\n",
        md_table(ctx["calibration"]), "\n",
        "## 4. Cost-sensitive decisioning\n",
        "Illustrative cost assumptions (NOT real financial figures): "
        f"`{m['cost_config']}`. Thresholds are optimised on validation using calibrated "
        "probabilities; test rows use those frozen thresholds.\n",
        f"Optimised policy: review >= {m['review_threshold']:.4f}, block >= {m['block_threshold']:.4f}; "
        f"binary optimum threshold = {ctx['binary_threshold']:.4f}.\n",
        md_table(ctx["policies"][["split", "policy", "n_approve", "n_review", "n_block",
                                  "fraud_approved(missed)", "legit_blocked(false_block)",
                                  "total_cost", "cost_per_1000"]], ".2f"), "\n",
        "Decision outcomes on test with the optimised 3-way policy:\n",
        md_table(ctx["decision_matrix"]), "\n",
        "## 5. SHAP - top features (mean |SHAP|, validation sample)\n",
        md_table(ctx["shap_top"].head(10), ".5f"), "\n",
        "Plots: `shap_global_importance.png`, `shap_beeswarm.png`, `shap_local_*.png`. "
        "Features V1-V28 are anonymised PCA components.\n",
        "## 6. Assumptions and limitations\n",
        *[f"- {x}" for x in ctx["limitations"]], "",
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
