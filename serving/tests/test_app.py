"""API contract tests. Needs serving/model/forest.joblib (run serving/train_mlflow.py first)."""
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app import FEATURES, MAX_BATCH, app

MODEL = Path(__file__).resolve().parents[1] / "model/forest.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="train the model first")

FIRE = {name: 0.0 for name in FEATURES} | {
    "lat": 38.5, "lon": -121.7, "season_sin": 0.5, "season_cos": -0.87, "hour": 14,
    "prior_starts": 40, "prior_large_share": 0.02, "years_since_large": None,
    "agency": "ST/C&L", "owner": "PRIVATE"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model").json()
    assert info["features"] == FEATURES and 0 < info["top10_threshold"] < 1


def test_predict_single_and_batch(client):
    r = client.post("/predict", json={"fires": [FIRE, FIRE | {"wx_vs_max": 9.0}]})
    assert r.status_code == 200 and "X-Process-Time-Ms" in r.headers
    preds = r.json()["predictions"]
    assert len(preds) == 2
    for p in preds:
        assert 0 <= p["probability"] <= 1 and 0 <= p["raw_score"] <= 1
        assert isinstance(p["top10_flag"], bool)


def test_missing_numeric_is_imputed(client):
    fire = {k: v for k, v in FIRE.items() if k not in ("hour", "wx_erc_max")}
    p = client.post("/predict", json={"fires": [fire]}).json()["predictions"][0]
    assert math.isfinite(p["probability"])


def test_unknown_category_accepted(client):
    r = client.post("/predict", json={"fires": [FIRE | {"agency": "NEW_AGENCY"}]})
    assert r.status_code == 200


def test_validation_errors(client):
    assert client.post("/predict", json={"fires": []}).status_code == 422
    assert client.post("/predict", json={"fires": [FIRE | {"lat": "north"}]}).status_code == 422
    assert client.post("/predict", json={"fires": [{"lat": 1.0}]}).status_code == 422  # no agency/owner
    assert client.post("/predict", json={"fires": [FIRE] * (MAX_BATCH + 1)}).status_code == 422
