import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api import app

sample_flow = {
    "dur": 0.12,
    "spkts": 10,
    "dpkts": 8,
    "sbytes": 512,
    "dbytes": 1024,
    "rate": 140.5,
    "sttl": 64,
    "dttl": 64,
    "sload": 32000.0,
    "dload": 64000.0,
    "sinpkt": 12.5,
    "dinpkt": 15.0,
    "proto": "tcp",
    "service": "http",
    "state": "FIN",
}

fake_config = """
features:
  numeric_cols: [dur, spkts, dpkts, sbytes, dbytes, rate, sttl, dttl, sload, dload, sinpkt, dinpkt]
  categorical_cols: [proto, service, state]
model:
  name: "DefenceIntrusionDetectors"
  alias: "Champion"
  tracking_uri: "sqlite:///mlruns.db"
"""


def get_test_client():
    fake_model = MagicMock()
    fake_model.predict_proba.return_value = [[0.15, 0.85]]
    return (
        patch("src.api.mlflow.set_tracking_uri"),
        patch("src.api.mlflow.sklearn.load_model", return_value=fake_model),
        patch.object(Path, "read_text", side_effect=[fake_config, json.dumps({"threshold": 0.42})]),
        TestClient(app),
    )


def test_health():
    p1, p2, p3, tc = get_test_client()
    with p1, p2, p3, tc as client:
        res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_predict_ok():
    p1, p2, p3, tc = get_test_client()
    with p1, p2, p3, tc as client:
        res = client.post("/predict", json=[sample_flow])
    assert res.status_code == 200
    assert res.json()["count"] == 1
    assert res.json()["results"][0]["is_intrusion"] is True


def test_predict_empty():
    p1, p2, p3, tc = get_test_client()
    with p1, p2, p3, tc as client:
        res = client.post("/predict", json=[])
    assert res.status_code == 400


def test_predict_bad_input():
    bad = sample_flow.copy()
    bad["dur"] = -1.0
    p1, p2, p3, tc = get_test_client()
    with p1, p2, p3, tc as client:
        res = client.post("/predict", json=[bad])
    assert res.status_code == 422