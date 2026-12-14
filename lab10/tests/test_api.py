import json

import numpy as np

from service.model import Classifier


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_predict_valid(client, fixed_test_set):
    images, labels = fixed_test_set
    r = client.post("/predict", json={"image": images[0].tolist()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1) < 1e-4
    assert 0 <= body["predicted_class"] < 10
    assert body["confidence"] == max(body["probabilities"])


def test_wrong_shape_is_400(client):
    r = client.post("/predict", json={"image": np.zeros((28, 27)).tolist()})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_out_of_range_is_400(client):
    r = client.post("/predict", json={"image": np.full((28, 28), 255.0).tolist()})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_missing_field_is_400(client):
    r = client.post("/predict", json={"pixels": []})
    assert r.status_code == 400
    assert "image" in r.json()["detail"]


def test_not_numbers_is_400(client):
    r = client.post("/predict", json={"image": [["a"] * 28] * 28})
    assert r.status_code == 400


def test_not_json_is_400(client):
    r = client.post("/predict", content=b"hello", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_model_loaded_once(client, fixed_test_set):
    images, _ = fixed_test_set
    before = Classifier.load_count
    for i in range(5):
        client.post("/predict", json={"image": images[i].tolist()})
    assert Classifier.load_count == before


def test_every_request_logged(client, fixed_test_set):
    images, _ = fixed_test_set
    for i in range(3):
        client.post("/predict", json={"image": images[i].tolist()})
    client.post("/predict", json={"image": [[0.0]]})  # rejected -> not a prediction, not logged
    lines = client.log_path.read_text().splitlines()
    assert len(lines) == 3
    rec = json.loads(lines[0])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in rec
