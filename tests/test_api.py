import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="module")
def client(trained):
    with TestClient(create_app(trained["artifacts"])) as c:
        yield c


@pytest.fixture()
def no_model_client(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_loaded": True}


def test_model_info_hides_internals(client):
    body = client.get("/model-info").json()
    assert body["model_version"] and body["decision_policy"]["review_threshold"] >= 0
    assert "path" not in str(body).lower() and "joblib" not in str(body)
    assert body["is_synthetic"] is True


def test_predict_valid(client, sample_row):
    r = client.post("/predict", json=sample_row)
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["fraud_probability"] <= 1
    assert b["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert b["model_version"].startswith("1.0.0")
    assert b["explanation"] is None
    pol = b["decision_policy"]
    expected = ("BLOCK" if b["fraud_probability"] >= pol["block_threshold"] else
                "REVIEW" if b["fraud_probability"] >= pol["review_threshold"] else "APPROVE")
    assert b["decision"] == expected


def test_predict_with_explanation(client, sample_row):
    b = client.post("/predict?explain=true", json=sample_row).json()
    assert b["explanation"]["summary"]
    assert 1 <= len(b["explanation"]["top_factors"]) <= 5


def test_predict_missing_field(client, sample_row):
    bad = {k: v for k, v in sample_row.items() if k != "V1"}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_wrong_type(client, sample_row):
    assert client.post("/predict", json={**sample_row, "Amount": "abc"}).status_code == 422


def test_predict_negative_amount(client, sample_row):
    assert client.post("/predict", json={**sample_row, "Amount": -5}).status_code == 422


def test_predict_extra_field_rejected(client, sample_row):
    assert client.post("/predict", json={**sample_row, "hack": 1}).status_code == 422


def test_predict_nan_rejected(client, sample_row):
    raw = '{' + ",".join(f'"{k}": {v}' for k, v in sample_row.items() if k != "V2") + ', "V2": NaN}'
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_missing_artifacts_degrade_gracefully(no_model_client, sample_row):
    assert no_model_client.get("/health").json() == {"status": "degraded", "model_loaded": False}
    assert no_model_client.get("/model-info").status_code == 503
    r = no_model_client.post("/predict", json=sample_row)
    assert r.status_code == 503 and "Train" in r.json()["detail"]
