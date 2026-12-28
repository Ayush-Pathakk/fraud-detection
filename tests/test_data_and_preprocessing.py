import numpy as np
import pandas as pd
import pytest

from src import data as D
from src.preprocessing import FEATURE_NAMES, build_pipeline, engineer_features
from sklearn.linear_model import LogisticRegression


@pytest.fixture(scope="module")
def df():
    return D.generate_synthetic(5_000, 0.05, seed=1)


def test_clean_removes_duplicates_and_bad_labels(df):
    dirty = pd.concat([df, df.iloc[:10]], ignore_index=True)
    dirty.loc[0, D.TARGET] = np.nan
    clean, rep = D.clean(dirty)
    assert not clean.duplicated().any()
    assert set(clean[D.TARGET].unique()) <= {0, 1}
    assert rep["rows_dropped_invalid_label"] == 1
    assert rep["rows_dropped_duplicates"] >= 10


def test_split_is_stratified_and_disjoint(df):
    clean, _ = D.clean(df)
    tr, va, te = D.split(clean, seed=0)
    assert len(tr) + len(va) + len(te) == len(clean)
    rates = [s[D.TARGET].mean() for s in (tr, va, te)]
    assert max(rates) - min(rates) < 0.01
    D.check_leakage(tr, va, te)


def test_leakage_check_detects_overlap(df):
    clean, _ = D.clean(df)
    tr, va, te = D.split(clean)
    with pytest.raises(ValueError, match="leakage"):
        D.check_leakage(tr, pd.concat([va, tr.iloc[:3]]), te)


def test_load_real_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        D.load_data(tmp_path / "nope.csv", source="real")


def test_auto_falls_back_to_labelled_synthetic(tmp_path):
    with pytest.warns(UserWarning, match="SYNTHETIC"):
        _, label = D.load_data(tmp_path / "nope.csv", source="auto", n_synthetic=500)
    assert label == "synthetic"


def test_engineer_features_shape_and_no_mutation(df):
    X = df[D.RAW_FEATURES].copy()
    before = X.copy()
    out = engineer_features(X)
    assert list(out.columns) == FEATURE_NAMES
    assert "Time" not in out and "Amount" not in out
    pd.testing.assert_frame_equal(X, before)
    assert out["hour_sin"].between(-1, 1).all()


def test_engineer_features_missing_column_raises(df):
    with pytest.raises(ValueError, match="Missing"):
        engineer_features(df[D.RAW_FEATURES].drop(columns=["V3"]))


def test_pipeline_imputes_missing_values(df):
    clean, _ = D.clean(df)
    X, y = D.split_xy(clean)
    assert X.isna().any().any()
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    assert np.isfinite(pipe.predict_proba(X)).all()
