"""End-to-end training: data -> models -> calibration -> thresholds -> SHAP -> artifacts.

Usage:  python -m src.train [--data-source auto|real|synthetic] [--quick]
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from src import data as D
from src.calibration import calibrate, calibration_table, plot_reliability
from src.evaluate import (best_f1_threshold, evaluate_scores, plot_confusion_matrices,
                          plot_cost_curve, plot_pr_curves, write_report)
from src.explainability import (build_explainer, global_importance, save_global_plots,
                                save_local_plot, shap_values)
from src.preprocessing import build_pipeline, transform_features
from src.threshold_optimizer import (CostConfig, binary_cost_curve, cost_summary, decide_array_labels,
                                     optimize_thresholds)

MODEL_VERSION = "1.0.0"
CANDIDATES = ("logistic_regression", "random_forest")


def build_estimators(seed: int, quick: bool) -> dict:
    return {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=60 if quick else 200, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    }


def run_training(*, data_source: str = "auto", data_path=None, artifacts_dir="artifacts",
                 reports_dir="reports", cost_config: CostConfig | None = None,
                 quick: bool = False, n_synthetic: int = 100_000, fraud_rate: float = 0.005,
                 fpr_target: float = 0.01, seed: int = D.SEED, make_plots: bool = True) -> dict:
    cfg = cost_config or CostConfig()
    art, rep = Path(artifacts_dir), Path(reports_dir)
    art.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)

    raw, source = D.load_data(data_path, data_source, n_synthetic, fraud_rate, seed)
    df, clean_report = D.clean(raw)
    train, val, test = D.split(df, seed)
    D.check_leakage(train, val, test)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (D.split_xy(s) for s in (train, val, test))
    data_summary = {**clean_report, **D.imbalance_summary(df)}
    splits = {k: D.imbalance_summary(s) for k, s in (("train", train), ("val", val), ("test", test))}

    estimators = build_estimators(seed, quick)
    fitted = {n: build_pipeline(e).fit(Xtr, ytr) for n, e in estimators.items()}
    raw_scores = {n: {"val": p.predict_proba(Xva)[:, 1], "test": p.predict_proba(Xte)[:, 1]}
                  for n, p in fitted.items()}

    # Cross-fit on training data; select calibration by validation Brier score.
    cal_models, cal_scores, calib_rows = {}, {}, []
    for n in CANDIDATES:
        best = None
        for method in ("sigmoid", "isotonic"):
            cal = calibrate(build_pipeline(estimators[n]), Xtr, ytr, method, seed=seed)
            pv = cal.predict_proba(Xva)[:, 1]
            b = brier_score_loss(yva, pv)
            calib_rows.append({"model": n, "variant": f"calibrated ({method})", "brier": b,
                               "mean_predicted_prob": pv.mean(), "observed_fraud_rate": yva.mean()})
            if best is None or b < best[0]:
                best = (b, method, cal)
        _, method, cal = best
        cal_models[n] = (method, cal)
        cal_scores[n] = {"val": cal.predict_proba(Xva)[:, 1], "test": cal.predict_proba(Xte)[:, 1],
                         "method": method}
        raw_row = calibration_table(yva, {"uncalibrated": raw_scores[n]["val"]}).iloc[0].to_dict()
        calib_rows.append({"model": n, **raw_row})
    calib_df = pd.DataFrame(calib_rows).sort_values(["model", "variant"]).reset_index(drop=True)

    # Select thresholds on validation, then apply them to test data.
    fkey = f"recall_at_{fpr_target:.0%}_fpr"
    variants = [("baseline", "baseline", raw_scores["baseline"])]
    for n in CANDIDATES:
        variants.append((n, "uncalibrated", raw_scores[n]))
    for n in CANDIDATES:
        variants.append((n, f"calibrated ({cal_scores[n]['method']})", cal_scores[n]))
    rows = []
    for name, variant, s in variants:
        thr = best_f1_threshold(yva, s["val"])
        for split_name, y, sc in (("val", yva, s["val"]), ("test", yte, s["test"])):
            rows.append({"model": name, "variant": variant, "split": split_name,
                         **evaluate_scores(y, sc, thr, fpr_target)})
    evaluation = pd.DataFrame(rows)

    # Model selection uses validation PR-AUC.
    val_ap = {n: average_precision_score(yva, cal_scores[n]["val"]) for n in CANDIDATES}
    best = max(val_ap, key=val_ap.get)
    method, cal_model = cal_models[best]
    base_pipeline = fitted[best]
    p_val, p_test = cal_scores[best]["val"], cal_scores[best]["test"]
    r_val, r_test = raw_scores[best]["val"], raw_scores[best]["test"]

    # Optimize decision thresholds on validation only.
    opt3 = optimize_thresholds(yva, p_val, cfg, allow_review=True)
    opt2 = optimize_thresholds(yva, p_val, cfg, allow_review=False)
    inf = float("inf")
    policies_spec = [
        ("Approve everything", inf, inf, "cal"),
        ("Default 0.5, binary, uncalibrated scores", 0.5, 0.5, "raw"),
        ("Default 0.5, binary, calibrated probs", 0.5, 0.5, "cal"),
        ("Optimised binary threshold, calibrated", opt2.block_threshold, opt2.block_threshold, "cal"),
        ("Optimised APPROVE/REVIEW/BLOCK, calibrated", opt3.review_threshold, opt3.block_threshold, "cal"),
    ]
    pol_rows = []
    for split_name, y, pc, pr in (("val", yva, p_val, r_val), ("test", yte, p_test, r_test)):
        for label, rt, bt, which in policies_spec:
            s = cost_summary(y, pc if which == "cal" else pr, rt, bt, cfg)
            pol_rows.append({"split": split_name, "policy": label, **s})
    policies = pd.DataFrame(pol_rows)

    labels = decide_array_labels(p_test, opt3.review_threshold, opt3.block_threshold)
    decision_matrix = (pd.crosstab(pd.Series(labels, name="decision"),
                                   pd.Series(np.where(yte == 1, "fraud", "legit"), name="actual"))
                       .reindex(["APPROVE", "REVIEW", "BLOCK"]).fillna(0).astype(int)
                       .reset_index())

    # Explain the base model on a validation sample.
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(yva.values == 1)[:300]
    legit_idx = rng.choice(np.flatnonzero(yva.values == 0), min(1000, (yva == 0).sum()), replace=False)
    sample_idx = np.sort(np.concatenate([fraud_idx, legit_idx]))
    Zs = transform_features(base_pipeline, Xva.iloc[sample_idx])
    bg_idx = rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)
    background = transform_features(base_pipeline, Xtr.iloc[bg_idx])
    explainer = build_explainer(base_pipeline, background)
    sv = shap_values(explainer, Zs)
    shap_top = global_importance(sv)

    if make_plots:
        plot_pr_curves(yte, {f"{n} ({v})": s["test"] for n, v, s in variants
                             if v != "uncalibrated"}, rep / "pr_curves_test.png")
        cms = {}
        for n, v, _ in variants:
            r = evaluation[(evaluation.model == n) & (evaluation.variant == v) &
                           (evaluation.split == "test")].iloc[0]
            if v != "uncalibrated":
                cms[f"{n}\n{v}"] = (r.tn, r.fp, r.fn, r.tp)
        plot_confusion_matrices(cms, rep / "confusion_matrices_test.png")
        plot_reliability(yva, {"uncalibrated": r_val, f"calibrated ({method})": p_val},
                         rep / "calibration_reliability.png",
                         title=f"Reliability diagram - {best} (validation)")
        opt_bin_cost = cost_summary(yva, p_val, opt2.block_threshold, opt2.block_threshold, cfg)["total_cost"]
        def_cost = cost_summary(yva, p_val, 0.5, 0.5, cfg)["total_cost"]
        plot_cost_curve(binary_cost_curve(yva, p_val, cfg), def_cost, opt2.block_threshold,
                        opt_bin_cost, rep / "cost_vs_threshold.png")
        save_global_plots(sv, Zs, rep)
        vi = yva.reset_index(drop=True)
        scores_v = pd.Series(p_val)
        for tag, mask, title in (("fraud_example", vi == 1, "Highest-scoring real fraud (validation)"),
                                 ("false_positive_example", vi == 0, "Highest-scoring legitimate transaction (validation)")):
            i = int(scores_v[mask].idxmax())
            z = transform_features(base_pipeline, Xva.iloc[[i]])
            save_local_plot(explainer, shap_values(explainer, z)[0], z.iloc[0],
                            rep / f"shap_local_{tag}.png", title)

    test_row = evaluation[(evaluation.model == best) & (evaluation.variant.str.startswith("calibrated"))
                          & (evaluation.split == "test")].iloc[0]
    meta = {
        "model_version": MODEL_VERSION + ("+synthetic" if source == "synthetic" else ""),
        "model_name": best,
        "calibration_method": method,
        "data_source": source,
        "is_synthetic": source == "synthetic",
        "seed": seed,
        "fpr_target": fpr_target,
        "review_threshold": opt3.review_threshold,
        "block_threshold": opt3.block_threshold,
        "binary_threshold": opt2.block_threshold,
        "cost_config": cfg.to_dict(),
        "features": D.RAW_FEATURES,
        "test_metrics": {k: float(test_row[k]) for k in ("pr_auc", "roc_auc", "brier", fkey)},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__},
    }
    joblib.dump(cal_model, art / "calibrated_model.joblib")
    joblib.dump(base_pipeline, art / "base_pipeline.joblib")
    joblib.dump(background, art / "shap_background.joblib")
    (art / "metadata.json").write_text(json.dumps(meta, indent=2))

    evaluation.to_csv(rep / "model_comparison.csv", index=False)
    calib_df.to_csv(rep / "calibration_comparison.csv", index=False)
    policies.to_csv(rep / "cost_comparison.csv", index=False)
    shap_top.to_csv(rep / "shap_global_importance.csv", index=False)
    ex = {"high_risk_example": test.loc[int(np.argmax(p_test)), D.RAW_FEATURES].to_dict(),
          "typical_legit_example": test.loc[int(np.flatnonzero(yte.values == 0)[0]), D.RAW_FEATURES].to_dict()}
    (rep / "example_requests.json").write_text(json.dumps(ex, indent=2))

    limitations = [
        "Cost figures are illustrative assumptions, not real financial data; no real savings are claimed.",
        "Thresholds are tuned on one validation split; with few frauds the optimum is noisy (a different seed/split will shift it).",
        "V1-V28 are PCA components computed by the dataset publisher on all rows before splitting (mild unsupervised leakage outside our control); `Time` is used only as hour-of-day.",
        "Duplicates were removed before splitting so identical rows cannot cross splits.",
        "SHAP explains the base (uncalibrated) model's output; features are anonymised so explanations are not business-readable beyond direction/size.",
        "Static, offline data: no concept drift, adversarial adaptation or latency evaluation.",
    ]
    if source == "synthetic":
        limitations.insert(0, "Results come from SYNTHETIC data and are not real-world performance.")
    write_report({"meta": meta, "data_summary": data_summary, "splits": splits,
                  "evaluation": evaluation, "calibration": calib_df, "policies": policies,
                  "decision_matrix": decision_matrix, "shap_top": shap_top,
                  "binary_threshold": opt2.block_threshold, "limitations": limitations},
                 rep / "evaluation_report.md")
    return {"metadata": meta, "evaluation": evaluation, "calibration": calib_df,
            "policies": policies, "decision_matrix": decision_matrix, "shap_top": shap_top,
            "data_summary": data_summary}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-source", default="auto", choices=["auto", "real", "synthetic"])
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--quick", action="store_true", help="fewer trees (faster)")
    ap.add_argument("--missed-fraud-cost", type=float, default=CostConfig.missed_fraud_cost)
    ap.add_argument("--false-block-cost", type=float, default=CostConfig.false_block_cost)
    ap.add_argument("--review-cost", type=float, default=CostConfig.review_cost)
    ap.add_argument("--review-catch-rate", type=float, default=CostConfig.review_catch_rate)
    a = ap.parse_args()
    cfg = CostConfig(a.missed_fraud_cost, a.false_block_cost, a.review_cost, a.review_catch_rate)
    out = run_training(data_source=a.data_source, data_path=a.data_path,
                       artifacts_dir=a.artifacts_dir, reports_dir=a.reports_dir,
                       cost_config=cfg, quick=a.quick)
    m = out["metadata"]
    print(f"Deployed: {m['model_name']} ({m['calibration_method']}) data={m['data_source']}")
    print(f"Thresholds: review>={m['review_threshold']:.4f} block>={m['block_threshold']:.4f}")
    print(f"Test metrics: {m['test_metrics']}")
    print(f"Report: {a.reports_dir}/evaluation_report.md")


if __name__ == "__main__":
    main()
