import pytest

from src import data as D
from src.train import run_training


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Train once on a small synthetic set (fast) into temp dirs."""
    root = tmp_path_factory.mktemp("run")
    out = run_training(data_source="synthetic", n_synthetic=12_000, fraud_rate=0.02,
                       quick=True, artifacts_dir=root / "artifacts",
                       reports_dir=root / "reports", make_plots=True)
    return {"out": out, "artifacts": root / "artifacts", "reports": root / "reports"}


@pytest.fixture(scope="session")
def sample_row():
    df, _ = D.clean(D.generate_synthetic(2_000, 0.05, seed=7))
    return df[D.RAW_FEATURES].iloc[0].to_dict()
