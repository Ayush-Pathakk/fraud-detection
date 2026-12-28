import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss

from app.services.prediction import ModelArtifactsMissingError, PredictionService
from src import data as D
from src.calibration import calibrate
from src.evaluate import recall_at_fpr
from src.preprocessing import build_pipeline
from src.threshold_optimizer import (CostConfig, Decision, cost_summary, decide,
                                     optimize_thresholds)
from sklearn.linear_model import LogisticRegression


def test_training_outputs_and_artifacts(trained):
    for f in ("calibrated_model.joblib", "base_pipeline.joblib", "metadata.json"):
        assert (trained["artifacts"] / f).exists()
    for f in ("evaluation_report.md", "model_comparison.csv", "calibration_reliability.png",
              "shap_global_importance.png", "shap_local_fraud_example.png"):
        assert (trained["reports"] / f).exists()


def test_model_loads_and_probability_valid(trained, sample_row):
    svc = PredictionService.load(trained["artifacts"])
    p = svc.predict_proba(sample_row)
    assert 0.0 <= p <= 1.0


def test_models_beat_baseline_on_pr_auc(trained):
    ev = trained["out"]["evaluation"]
    base = ev[(ev.model == "baseline") & (ev.split == "val")].pr_auc.iloc[0]
    best = ev[(ev.model != "baseline") & (ev.split == "val")].pr_auc.max()
    assert best > 3 * base


def test_missing_artifacts_raise(tmp_path):
    with pytest.raises(ModelArtifactsMissingError):
        PredictionService.load(tmp_path)


def test_corrupt_artifacts_raise(trained, tmp_path):
    for f in ("calibrated_model.joblib", "base_pipeline.joblib", "metadata.json"):
        (tmp_path / f).write_text("garbage")
    with pytest.raises(ModelArtifactsMissingError):
        PredictionService.load(tmp_path)


def test_training_is_reproducible(trained, tmp_path):
    from src.train import run_training
    again = run_training(data_source="synthetic", n_synthetic=12_000, fraud_rate=0.02, quick=True,
                         artifacts_dir=tmp_path / "a", reports_dir=tmp_path / "r", make_plots=False)
    cols = ["model", "variant", "split", "pr_auc", "roc_auc", "brier"]
    pd.testing.assert_frame_equal(trained["out"]["evaluation"][cols], again["evaluation"][cols])
    assert trained["out"]["metadata"]["block_threshold"] == again["metadata"]["block_threshold"]


def test_calibration_improves_brier_for_class_weighted_lr():
    df, _ = D.clean(D.generate_synthetic(12_000, 0.02, seed=3))
    tr, va, _ = D.split(df)
    Xtr, ytr = D.split_xy(tr); Xva, yva = D.split_xy(va)
    raw = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000)).fit(Xtr, ytr)
    cal = calibrate(build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000)),
                    Xtr, ytr, "sigmoid")
    b_raw = brier_score_loss(yva, raw.predict_proba(Xva)[:, 1])
    p_cal = cal.predict_proba(Xva)[:, 1]
    assert brier_score_loss(yva, p_cal) < b_raw
    assert 0 <= p_cal.min() and p_cal.max() <= 1
    assert abs(p_cal.mean() - yva.mean()) < 0.01


def test_calibration_rejects_bad_method():
    with pytest.raises(ValueError):
        calibrate(None, None, None, "bogus")


@pytest.mark.parametrize("p,expected", [
    (0.0, Decision.APPROVE), (0.0999, Decision.APPROVE), (0.1, Decision.REVIEW),
    (0.6999, Decision.REVIEW), (0.7, Decision.BLOCK), (1.0, Decision.BLOCK)])
def test_decide_boundaries(p, expected):
    assert decide(p, 0.1, 0.7) is expected


@pytest.mark.parametrize("rt,bt", [(0.8, 0.2), (-0.1, 0.5), (0.2, 1.5)])
def test_invalid_policy_rejected(rt, bt):
    with pytest.raises(ValueError):
        decide(0.5, rt, bt)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
def test_invalid_probability_rejected(p):
    with pytest.raises(ValueError):
        decide(p, 0.1, 0.7)


def test_cost_config_validation():
    with pytest.raises(ValueError):
        CostConfig(review_catch_rate=1.5)
    with pytest.raises(ValueError):
        CostConfig(missed_fraud_cost=-1)


def test_cost_summary_hand_computed():
    cfg = CostConfig(100, 10, 1, 0.5)
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.3, 0.4, 0.05, 0.95])
    # block: idx0 (fraud), idx4 (legit); review: idx1 (fraud), idx2 (legit); approve: idx3
    s = cost_summary(y, p, 0.2, 0.8, cfg)
    assert s["total_cost"] == 1 * 2 + 0.5 * 100 * 1 + 10 * 1  # 2 reviews + missed review + 1 false block


def test_optimizer_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.1).astype(int)
    p = np.clip(rng.normal(0.1 + 0.5 * y, 0.2), 0, 1)
    cfg = CostConfig()
    res = optimize_thresholds(y, p, cfg)
    cand = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 501)),
                                     np.geomspace(1e-4, 1, 120), [0.0, 1.0]]).clip(0, 1))
    brute = min(cost_summary(y, p, a, b, cfg)["total_cost"]
                for a, b in itertools.product(cand, cand) if a <= b)
    assert res.total_cost == pytest.approx(brute)
    assert res.review_threshold <= res.block_threshold


def test_optimized_not_worse_than_default_and_review_not_worse_than_binary():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.03).astype(int)
    p = np.clip(rng.beta(1, 30, 2000) + 0.5 * y * rng.random(2000), 0, 1)
    cfg = CostConfig()
    default = cost_summary(y, p, 0.5, 0.5, cfg)["total_cost"]
    binary = optimize_thresholds(y, p, cfg, allow_review=False).total_cost
    three = optimize_thresholds(y, p, cfg, allow_review=True).total_cost
    assert three <= binary <= default


def test_high_review_cost_removes_review_band():
    rng = np.random.default_rng(2)
    y = (rng.random(1000) < 0.05).astype(int)
    p = np.clip(rng.beta(1, 15, 1000) + 0.4 * y, 0, 1)
    res = optimize_thresholds(y, p, CostConfig(review_cost=1e6))
    s = cost_summary(y, p, res.review_threshold, res.block_threshold, CostConfig(review_cost=1e6))
    assert s["n_review"] == 0


def test_recall_at_fpr_bounds():
    y = np.array([0] * 98 + [1, 1])
    perfect = y.astype(float)
    assert recall_at_fpr(y, perfect, 0.01) == 1.0
    assert recall_at_fpr(y, np.zeros(100), 0.01) == 0.0
